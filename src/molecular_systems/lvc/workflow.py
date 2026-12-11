import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np

from chain_mapping.chain_coeffs.io import load_bath
from treetn.backend import BackendName
from treetn.dynamics import EvolutionRun, concatenate_evolution_runs, evolve, resolve_evolve_times, resolve_step_times
from treetn.networks import SiteOp, TreeTNO, TreeTNS, compute_site_op_expect_vals, embed_chi, tno_tensors_equal, validate_tns_tno_compatibility

from ..bath_chains import obb as obb_mod
from ..bath_chains.adaptive import ChainGrowth, FockGrowth, Hook, combine_hooks, initial_chain_fock_dims, initial_chain_lengths, make_chain_grow_hook, make_fock_grow_hook
from . import network
from .config import TTNConfig
from .plotting import plot_aie_run
from .pulses import GaussianPulse, make_pulse_hooks, pulse_metadata, resolve_pulse
from .results import AIEResumeData, AIERunResult, load_aie_resume_data, save_aie_ckpt, save_aie_run_outputs, write_aie_workflow_info
from .system import ElectronicSystem

RUN_MODES = ("absorption", "imaginary", "emission")


@dataclass(frozen=True)
class _AIEInputs:
    """State, operators, hooks and metadata that 'run_lvc_aie' builds once and every mode shares."""

    system: ElectronicSystem
    tns: TreeTNS
    tno: TreeTNO
    site_ops: tuple[SiteOp, ...]
    requested_chi_by_bond: dict[tuple[str, str], int]
    adaptive_basis_hook: Hook | None
    sites_to_record_phys_dims: tuple[str, ...]
    pulse: GaussianPulse | None
    update_tdep_ham: Callable[[TreeTNO, float], None] | None
    restore_static_ham: Callable[[TreeTNO], None] | None
    resume: AIEResumeData | None
    config: dict
    bath_path: Path


def _check_resume(resume: AIEResumeData, system: ElectronicSystem) -> None:
    """Reject a saved run without a mode, from another model, dipoles or energy reference, or with an inconsistent TNS and TNO."""
    metadata = resume.metadata
    if "run_mode" not in metadata:
        raise ValueError("Saved run metadata is missing run_mode.")
    if not np.array_equal(metadata["dipoles"], system.dipoles):
        raise ValueError("Resume dipoles differ from the configuration.")
    if "model" in metadata and str(metadata["model"]) != system.name:
        raise ValueError(f"Cannot resume {system.name} run from a checkpoint with model={str(metadata['model'])!r}.")
    if not np.isclose(float(metadata["energy_ref"]), system.frame_energy, rtol=0.0, atol=1e-14):
        raise ValueError("Resume energy reference differs from the configuration.")
    validate_tns_tno_compatibility(resume.evolution.latest_tns, resume.evolution.tno)


def _check_resume_tno(stored: TreeTNO, tno: TreeTNO, restore_static_ham: Callable[[TreeTNO], None] | None) -> None:
    """Reject a saved Hamiltonian that differs from the rebuilt static one; make_pulse_hooks checks the driven blocks."""
    if restore_static_ham is not None:
        stored = TreeTNO(stored.topology, {site: tensor.copy() for site, tensor in stored.site_tensors.items()})
        restore_static_ham(stored)
    # tno_tensors_equal also accepts the dense chain tensors of checkpoints written before they were banded.
    if stored.topology != tno.topology or any(not tno_tensors_equal(stored.site_tensors[site], tensor) for site, tensor in tno.site_tensors.items()):
        raise ValueError("Resume Hamiltonian/topology differs from the current coefficients and configuration.")


def _build_aie_inputs(
    system: ElectronicSystem,
    bath_path: str | Path,
    *,
    ttn_config: TTNConfig,
    temp_K: float,
    chain_growth: ChainGrowth | None,
    fock_growth: FockGrowth | None,
    pulse: GaussianPulse | None,
    resume_from: str | Path | None,
) -> _AIEInputs:
    """Load the bath and optional resume file, then build the TNS, TNO, observables, bond dimensions and hooks."""
    bath_path = Path(bath_path).expanduser().resolve()
    bath = load_bath(bath_path, temp_K=temp_K)
    resume = load_aie_resume_data(resume_from) if resume_from is not None else None
    if resume is not None:
        _check_resume(resume, system)
    net = network.resolve_network(system, bath, ttn_config=ttn_config)
    branches = net.branches
    phys_dim_by_site = None
    if chain_growth is not None and resume is None:
        lengths = initial_chain_lengths(branches, chain_init_len=chain_growth.init_len, lrc_tail_tol=chain_growth.lrc_tail_tol)
        phys_dim_by_site = initial_chain_fock_dims(branches, lengths)
        for branch in branches:
            print(f"Initial chain length {branch.anchor}: {lengths[branch.anchor]} active / {len(branch.sites)} maximum sites", flush=True)
    tns = resume.evolution.latest_tns if resume is not None else network.build_initial_tns(net, phys_dim_by_site=phys_dim_by_site, driven=pulse is not None)
    tno = network.build_tno(net, phys_dim_by_site=tns.phys_dim_by_site)
    requested_chi_by_bond = network.build_requested_chi(net)
    factories = network.bath_tno_factories(net)
    obb_hook = None
    if net.obb_layout is not None:
        obb_hook = obb_mod.make_leaf_bond_hook(net.obb_layout)
        print(f"OBB: {len(net.obb_layout.leaf_sites)} split sites, OBB dims {ttn_config.obb_dim_prof_by_coord}", flush=True)
    chain_hook = min_dim_by_site = None
    if chain_growth is not None:
        min_dim_by_site = {site: dim for branch in branches for site, dim in zip(branch.sites, branch.fock_dims)}
        chain_hook = make_chain_grow_hook(branches, factories, chain_growth, requested_chi_by_bond=requested_chi_by_bond)
    adaptive_basis_hook = combine_hooks(make_fock_grow_hook(factories, fock_growth, min_dim_by_site=min_dim_by_site), chain_hook, obb_hook)
    config = {
        **system.run_metadata(),
        **asdict(ttn_config),
        "router_layout": json.dumps(ttn_config.router_layout.tree),
        "chain_growth": None if chain_growth is None else asdict(chain_growth),
        "fock_growth": None if fock_growth is None else asdict(fock_growth),
    }

    pulse = resolve_pulse(pulse, resume)
    update_tdep_ham, restore_static_ham = make_pulse_hooks(pulse, energy_ref=system.frame_energy, blocks=network.build_pulse_blocks(net), resume=resume)
    if resume is not None:
        _check_resume_tno(resume.evolution.tno, tno, restore_static_ham)
    return _AIEInputs(
        system=system,
        tns=tns,
        tno=tno,
        site_ops=network.build_site_ops(net, fock_edge_offset=0 if fock_growth is None else fock_growth.offset),
        requested_chi_by_bond=requested_chi_by_bond,
        adaptive_basis_hook=adaptive_basis_hook,
        sites_to_record_phys_dims=tuple(site for branch in branches for site in branch.sites),
        pulse=pulse,
        update_tdep_ham=update_tdep_ham,
        restore_static_ham=restore_static_ham,
        resume=resume,
        config=config,
        bath_path=bath_path,
    )


def _apply_lab_frame_phase_to_dcfs(dcfs: dict[str, np.ndarray], *, times: np.ndarray, energy_ref: float, labels: tuple[str, ...]) -> dict[str, np.ndarray]:
    phase = np.exp(-1j * energy_ref * times)
    return {label: dcf * phase if label in labels else dcf for label, dcf in dcfs.items()}


def _resolve_evolve_times_by_mode(evolve_times_by_mode: Mapping[str, Sequence[float]]) -> dict[str, tuple[float, ...]]:
    """Validate each requested mode's grid; every grid starts at zero."""
    unknown_modes = set(evolve_times_by_mode).difference(RUN_MODES)
    if unknown_modes:
        raise ValueError(f"evolve_times_by_mode contains unknown run modes: {sorted(unknown_modes)}.")

    resolved_times: dict[str, tuple[float, ...]] = {}
    for mode, times in evolve_times_by_mode.items():
        resolved = resolve_evolve_times(times, label=f"evolve_times_by_mode[{mode!r}]")
        if not np.isclose(resolved[0], 0.0, rtol=0.0, atol=1e-12):
            raise ValueError(f"evolve_times_by_mode[{mode!r}] must start at zero.")
        resolved_times[mode] = resolved
    return resolved_times


def _resolve_resume_from(resume_from: tuple[str | Path, str] | None) -> tuple[Path | None, str]:
    """Return the saved file (or None) and the mode the workflow starts at."""
    if resume_from is None:
        return None, "absorption"
    try:
        path, start_mode = resume_from
    except (TypeError, ValueError) as exc:
        raise ValueError("resume_from must be a (path, mode) pair.") from exc
    start_mode = str(start_mode).strip().lower()
    if start_mode not in RUN_MODES:
        raise ValueError(f"resume_from mode must be one of {sorted(RUN_MODES)}, got {start_mode!r}.")
    return Path(path), start_mode


def _modes_to_run(requested_modes: Sequence[str], *, start_mode: str) -> tuple[str, ...]:
    """Return the requested modes in workflow order, skipping those before 'start_mode'."""
    if start_mode not in requested_modes:
        raise ValueError(f"evolve_times_by_mode must contain {start_mode!r} times.")
    return tuple(mode for mode in RUN_MODES[RUN_MODES.index(start_mode) :] if mode in requested_modes)


def _times_for_mode(times_by_mode: Mapping[str, Sequence[float]] | None, mode: str, *, label: str) -> Sequence[float]:
    if times_by_mode is None:
        return ()
    unknown_modes = set(times_by_mode).difference(RUN_MODES)
    if unknown_modes:
        raise ValueError(f"{label} contains unknown run modes: {sorted(unknown_modes)}.")
    return times_by_mode.get(mode, ())


def _prepare_emission_initial_tns(system: ElectronicSystem, source: TreeTNS) -> TreeTNS:
    """Replace S0 by the dipole-weighted excited amplitudes and normalize each branch."""
    root = source.site_tensors[network.SYS_SITE]
    root[..., 0] = sum(weight * root[..., i] for i, weight in enumerate(system.dipoles, start=1))
    ground = np.zeros((root.shape[-1],) * 2)
    ground[0, 0] = 1.0
    populations = compute_site_op_expect_vals(source, (
        SiteOp(label="S0", site=network.SYS_SITE, matrix=ground),
        SiteOp(label="excited", site=network.SYS_SITE, matrix=np.eye(root.shape[-1]) - ground),
    ))
    if any(value.real <= 0 for value in populations.values()):
        raise ValueError("Cannot normalize an emission doorway with a zero-norm ground or excited branch.")
    root[..., 0] /= populations["S0"].real**0.5
    root[..., 1:] /= populations["excited"].real**0.5
    return source


def run_lvc_aie(
    system: ElectronicSystem,
    bath_path: str | Path,
    *,
    ttn_config: TTNConfig,
    temp_K: float,
    evolve_times_by_mode: Mapping[str, Sequence[float]],
    chain_growth: ChainGrowth | None,
    fock_growth: FockGrowth | None,
    pulse: GaussianPulse | None = None,
    schmidt_times_by_mode: Mapping[str, Sequence[float]] | None = None,
    resume_from: tuple[str | Path, str] | None = None,
    ckpt_times_by_mode: Mapping[str, Sequence[float]] | None = None,
    ckpt_overwrite_by_mode: Mapping[str, bool] | None = None,
    write_times_by_mode: Mapping[str, Sequence[float]] | None = None,
    output_dir: str | Path | None = None,
    backend: BackendName = "auto",
    on_ckpt: Callable[[str, Path, float], None] | None = None,
) -> dict[str, AIERunResult]:
    """Run absorption, optional imaginary time, and optional emission for 'system'.

    Flow:
    1. Load the bath (and the saved run if resuming).
    2. Resolve the tree layout and build the TNS.
    3. Build the TNO, bond dimensions, observables, pulse hooks and adaptive-growth hooks.
    4. Propagate each requested mode in order, starting at the 'resume_from' mode when given. Imaginary time starts from absorption, emission starts from the latest of the two.

    A pulse applies only during absorption; later modes use the static Hamiltonian.

    Args:
        system: Electronic states, parameters and rotating-frame reference.
        bath_path: HDF5 bath file whose chains are anchored on 'system.coords'.
        ttn_config: Tree layout and dimensions.
        temp_K: Bath temperature in Kelvin expected in the bath file.
        evolve_times_by_mode: Initial and post-step times for each requested workflow mode.
        chain_growth: Chain growth, or None to activate every site. Resume keeps the saved active sites.
        fock_growth: Fock growth, or None to keep fixed Fock dimensions. Every bath site records its normalized Fock-edge population at 'fock_growth.offset' levels below top (top when None).
        pulse: Optional explicit absorption pulse in atomic units. Fresh driven runs start in S0; resume recovers the saved pulse when omitted.
        schmidt_times_by_mode: Post-step Schmidt-record times for each workflow mode.
        resume_from: Optional ('<mode>.h5' or checkpoint file, start mode). The saved mode continues when it is the start mode, and its times must contain the saved final time;
            a later start mode begins from the saved final TNS at zero. Requested modes before the start mode are skipped.
        ckpt_times_by_mode: Times at which each mode's file is written and also kept as '<mode>_t<time>.h5'.
        ckpt_overwrite_by_mode: Modes whose new checkpoint deletes the previous one written by this run (default False).
        write_times_by_mode: Times at which each mode's file is rewritten (and plotted) without a snapshot.
        output_dir: Output directory; each mode writes '<output_dir>/<mode>/<mode>.h5', rewritten at the write, checkpoint and final times.
        backend: Requested array backend.
        on_ckpt: Optional callback on_ckpt(mode, ckpt_path, time), called after each checkpoint is kept (and its predecessor removed when overwriting).

    Returns:
        Workflow results for the requested modes.
    """
    evolve_times_by_mode = _resolve_evolve_times_by_mode(evolve_times_by_mode)
    resume_path, start_mode = _resolve_resume_from(resume_from)
    modes = _modes_to_run(tuple(evolve_times_by_mode), start_mode=start_mode)
    ckpt_overwrite_by_mode = dict(ckpt_overwrite_by_mode or {})
    if unknown_modes := set(ckpt_overwrite_by_mode).difference(RUN_MODES):
        raise ValueError(f"ckpt_overwrite_by_mode contains unknown run modes: {sorted(unknown_modes)}.")
    output_dir = None if output_dir is None else Path(output_dir).expanduser().resolve()
    inputs = _build_aie_inputs(
        system,
        bath_path,
        ttn_config=ttn_config,
        temp_K=temp_K,
        chain_growth=chain_growth,
        fock_growth=fock_growth,
        pulse=pulse,
        resume_from=resume_path,
    )
    run_mode = partial(
        _run_mode,
        inputs,
        evolve_times_by_mode=evolve_times_by_mode,
        schmidt_times_by_mode=schmidt_times_by_mode,
        ckpt_times_by_mode=ckpt_times_by_mode,
        ckpt_overwrite_by_mode=ckpt_overwrite_by_mode,
        write_times_by_mode=write_times_by_mode,
        output_dir=output_dir,
        backend=backend,
        on_ckpt=on_ckpt,
    )

    resume = inputs.resume
    saved_mode = None if resume is None else resume.run_mode
    if saved_mode is not None and RUN_MODES.index(start_mode) < RUN_MODES.index(saved_mode):
        raise ValueError(f"Cannot start {start_mode} from a saved {saved_mode} run.")
    workflow_result: dict[str, AIERunResult] = {}
    source_tns, tno, source_mode = inputs.tns, inputs.tno, saved_mode
    for mode in modes:
        if mode == saved_mode:
            result = run_mode(mode, source_tns.copy(), tno, source_mode=None if mode == "absorption" else resume.source_mode(), resume_data=resume)
        else:
            initial_tns = _prepare_emission_initial_tns(system, source_tns.copy()) if mode == "emission" else source_tns.copy()
            source_path = resume.path if resume is not None and mode == start_mode else None
            result = run_mode(mode, initial_tns, tno, source_mode=source_mode, source_path=source_path)
        workflow_result[mode] = result
        source_tns, tno, source_mode = result.evolution.latest_tns, result.evolution.tno, mode
    if output_dir is not None:
        write_aie_workflow_info(workflow_result, output_dir)
    return workflow_result


def _run_mode(
    inputs: _AIEInputs,
    mode: str,
    initial_tns: TreeTNS,
    tno: TreeTNO,
    *,
    evolve_times_by_mode: Mapping[str, tuple[float, ...]],
    schmidt_times_by_mode: Mapping[str, Sequence[float]] | None,
    ckpt_times_by_mode: Mapping[str, Sequence[float]] | None,
    ckpt_overwrite_by_mode: Mapping[str, bool],
    write_times_by_mode: Mapping[str, Sequence[float]] | None,
    output_dir: Path | None,
    backend: BackendName,
    on_ckpt: Callable[[str, Path, float], None] | None = None,
    source_mode: str | None = None,
    resume_data: AIEResumeData | None = None,
    source_path: Path | None = None,
) -> AIERunResult:
    """Propagate one mode from 'initial_tns' (or extend 'resume_data') and write its outputs."""
    system, pulse = inputs.system, inputs.pulse
    phase_labels = ("dcf", *(f"dcf_{state}" for state in system.states))
    mode_pulse = pulse if mode == "absorption" else None
    mode_site_ops = inputs.site_ops if mode_pulse is None else tuple(op for op in inputs.site_ops if op.label not in phase_labels)
    if mode != "absorption" and inputs.restore_static_ham is not None:
        tno = TreeTNO(tno.topology, {site: tensor.copy() for site, tensor in tno.site_tensors.items()})
        inputs.restore_static_ham(tno)
    evolve_times = evolve_times_by_mode[mode]
    initial_time = 0.0 if resume_data is None else resume_data.final_time
    start_matches = np.flatnonzero(np.isclose(evolve_times, initial_time, rtol=1e-12, atol=1e-12))
    if start_matches.size == 0:
        raise ValueError(f"{mode} initial time {initial_time:g} must be present in evolve_times.")
    active_evolve_times = evolve_times[int(start_matches[0]) :]
    final_time = evolve_times[-1]

    schmidt_times = resolve_step_times(_times_for_mode(schmidt_times_by_mode, mode, label="schmidt_times_by_mode"), evolve_times=evolve_times, label="schmidt_times")
    ckpt_times = resolve_step_times(_times_for_mode(ckpt_times_by_mode, mode, label="ckpt_times_by_mode"), evolve_times=evolve_times, label="ckpt_times")
    write_times = resolve_step_times(_times_for_mode(write_times_by_mode, mode, label="write_times_by_mode"), evolve_times=evolve_times, label="write_times")
    schmidt_times = tuple(time for time in schmidt_times if time > initial_time + 1e-12)
    ckpt_times = tuple(time for time in ckpt_times if time > initial_time + 1e-12)
    write_times = tuple(time for time in write_times if time > initial_time + 1e-12)
    # Only package histories at intermediate write times; the final time is written after evolve.
    after_step_hook_times = tuple(sorted(time for time in {*ckpt_times, *write_times} if time != final_time))
    if (ckpt_times or write_times) and output_dir is None:
        raise ValueError("output_dir must be provided when ckpt_times or write_times is not empty.")

    if resume_data is None:
        initial_tns = embed_chi(initial_tns, requested_chi_by_bond=inputs.requested_chi_by_bond)

    def result_from_evolution(evolution: EvolutionRun) -> AIERunResult:
        corrected_measurements = _apply_lab_frame_phase_to_dcfs(evolution.measurements_by_label, times=evolution.times, energy_ref=system.frame_energy, labels=phase_labels)
        if mode_pulse is not None:
            corrected_measurements.update(pulse=mode_pulse(evolution.times), pulse_envelope=mode_pulse.envelope(evolution.times))
        evolution.measurements_by_label = corrected_measurements
        if resume_data is not None:
            evolution = concatenate_evolution_runs(resume_data.evolution, evolution)
            if mode_pulse is not None:
                evolution.measurements_by_label = {label: vals for label, vals in evolution.measurements_by_label.items() if label not in phase_labels and not label.startswith("dcf")}
        return AIERunResult(
            evolution=evolution,
            run_mode=mode,
            model_name=system.name,
            config=inputs.config,
            energy_ref=system.frame_energy,
            bath_path=inputs.bath_path,
            source_mode=source_mode,
            resume_from=source_path if resume_data is None else resume_data.path,
            extra_metadata=pulse_metadata(pulse, active=mode == "absorption"),
        )

    last_ckpt_path: Path | None = None

    def write_outputs(result: AIERunResult) -> None:
        nonlocal last_ckpt_path
        assert output_dir is not None
        h5_path = save_aie_run_outputs(result, output_dir / mode)[f"{mode}_h5"]
        current_time = float(result.evolution.times[-1])
        if current_time in ckpt_times:
            ckpt_path = save_aie_ckpt(h5_path, current_time)
            if ckpt_overwrite_by_mode.get(mode, False) and last_ckpt_path not in (None, ckpt_path):
                last_ckpt_path.unlink(missing_ok=True)
            last_ckpt_path = ckpt_path
            if on_ckpt is not None:
                on_ckpt(mode, ckpt_path, current_time)
        plot_aie_run(h5_path, system)

    after_step_hook: Callable[[EvolutionRun], None] | None = None
    if after_step_hook_times:

        def after_step_hook(evolution: EvolutionRun) -> None:
            write_outputs(result_from_evolution(evolution))

    evolution = evolve(
        initial_tns,
        tno,
        evolve_times=active_evolve_times,
        site_ops=mode_site_ops,
        schmidt_times=schmidt_times,
        imaginary_time=mode == "imaginary",
        normalize_after_step=mode == "imaginary",
        after_step_hook=after_step_hook,
        after_step_hook_times=after_step_hook_times,
        backend=backend,
        update_tdep_ham=inputs.update_tdep_ham if mode == "absorption" else None,
        adaptive_basis_hook=inputs.adaptive_basis_hook,
        sites_to_record_phys_dims=inputs.sites_to_record_phys_dims,
    )

    result = result_from_evolution(evolution)
    if output_dir is not None:
        write_outputs(result)
    return result
