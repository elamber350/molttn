from collections import deque
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from functools import partial
from time import perf_counter

import numpy as np

from ..algorithms.tree1tdvp import sweep
from ..backend import BackendName, array_module, resolve_backend
from ..backend.memory import _GPUMemoryRecorder
from ..backend.selection import _report_backend
from ..networks import TreeTNO, TreeTNS, validate_tns_tno_compatibility
from ..networks._validation import _validate_site_ops
from ..networks.environments import _compute_awa_child_envs
from ..networks.measurements import SiteOp, _resolve_site_ops, compute_site_op_expect_vals
from ..networks.tensor_product_trees import _ttn_to_backend
from ..networks.topology import Site
from ._validation import resolve_evolve_times, resolve_step_times
from .results import EvolutionRun
from .schmidt import _SchmidtRecorder

# Per-step run diagnostics recorded next to the measurements (wall time, GPU memory); not physical observables.
STEP_DIAGNOSTIC_LABELS = ("step_seconds", "gpu_peak_gib", "gpu_used_gib", "gpu_pool_gib")


def evolve(
    tns: TreeTNS,
    tno: TreeTNO,
    *,
    evolve_times: Sequence[float],
    site_ops: Sequence[SiteOp],
    schmidt_times: Sequence[float] | None = None,
    imaginary_time: bool = False,
    normalize_after_step: bool = False,
    update_tdep_ham: Callable[[TreeTNO, float], None] | None = None,
    adaptive_basis_hook: Callable[[TreeTNS, TreeTNO, dict[str, complex]], bool] | None = None,
    after_step_hook: Callable[[EvolutionRun], None] | None = None,
    after_step_hook_times: Sequence[float] | None = None,
    sites_to_record_phys_dims: Sequence[Site] = (),
    backend: BackendName = "auto",
    show_progress: bool = True,
    gpu_peak_every: int = 10,
) -> EvolutionRun:
    """Time-evolve a TreeTNS.

    Args:
        tns: Initial TreeTNS.
        tno: Hamiltonian.
        evolve_times: Times of the initial state and each subsequent sweep.
        site_ops: Local operators to record measurements for.
        schmidt_times: Times at which to record bond Schmidt spectra.
        imaginary_time: Whether to use imaginary-time propagation.
        normalize_after_step: Whether to normalize the TreeTNS after each sweep (for imaginary-time propagation).
        update_tdep_ham: Callback update_tdep_ham(tno, time) that sets the time-dependence of the Hamiltonian; it may edit tensors in place.
            During timesteps the time is set to the midpoint of current and previous times for second-order accuracy.
            Also called initially and at endpoints so that measurements of H (i.e. the energy) are correct and checkpoints contain psi(t) and H(t) rather than H(t-dt/2).
        adaptive_basis_hook: Callback invoked before each sweep with the latest measurements. Intended use is updating the state and Hamiltonian to adapt the basis.
            Return True to rebuild measurement operators. Virtual bond growth recanonicalizes and rebuilds environments.
            Changed TNO tensors must be new arrays, not in-place edits, since their banded forms are cached.
        after_step_hook: Callback invoked after each sweep on current EvolutionRun. Intended use is checkpointing and writing.
        after_step_hook_times: Times at which to invoke after_step_hook. None invokes it after every sweep.
        sites_to_record_phys_dims: Sites whose current dimensions are saved as 'phys_dim_<site>' measurements.
        backend: Array backend to use. The resolved backend is always printed.
        show_progress: Whether to print per-step timing and a rolling remaining-time estimate.
        gpu_peak_every: On CuPy, record the peak live GPU memory during every this-many-th sweep ('gpu_peak_gib', NaN on other steps); 0 disables.
            The peak uses a CuPy allocation hook costing ~1-4% of a tracked step, hence the default 10.
            Every step also records 'step_seconds' (basis growth + sweep) and, on CuPy, 'gpu_used_gib' (live after the step) and 'gpu_pool_gib' (reserved by CuPy).

    Returns:
        EvolutionRun object.
    """
    # Validate/prepare time grids and tensors
    evolve_times = resolve_evolve_times(evolve_times)
    schmidt_times = resolve_step_times(schmidt_times, evolve_times=evolve_times, label="schmidt_times")
    after_step_hook_time_set = None if after_step_hook_times is None else set(resolve_step_times(after_step_hook_times, evolve_times=evolve_times, label="after_step_hook_times"))
    backend = resolve_backend(backend)
    _report_backend(backend)
    tns, tno = _ttn_to_backend(tns, backend), _ttn_to_backend(tno, backend)

    def set_ham_time(time: float) -> None:
        if update_tdep_ham is not None:
            topology = tno.topology
            shapes = {site: tensor.shape for site, tensor in tno.site_tensors.items()}
            update_tdep_ham(tno, time)
            tno._sparse_form_cache.clear()
            if tno.topology != topology or shapes != {site: tensor.shape for site, tensor in tno.site_tensors.items()}:
                raise ValueError("update_tdep_ham must preserve topology and tensor shapes.")
            validate_tns_tno_compatibility(tns, tno)

    set_ham_time(evolve_times[0])
    site_ops = _resolve_site_ops(site_ops, backend, tns.phys_dim_by_site)
    _validate_site_ops(tns, site_ops)
    validate_tns_tno_compatibility(tns, tno)
    tns.canonicalize()
    awa_child_env_by_site = _compute_awa_child_envs(tns, tno)
    term_counts: dict[tuple[Site, str], int] = {}
    root = tns.topology.root

    # Initialize measurement buffer for each site operator
    measurement_hist_by_label: dict[str, list[complex]] = {**{site_op.label: [] for site_op in site_ops}, "energy": [], "norm": []}
    for site in sites_to_record_phys_dims:
        label = f"phys_dim_{site}"
        if site not in tns.site_tensors or label in measurement_hist_by_label:
            raise ValueError(f"Invalid or duplicate physical-dimension measurement for {site!r}.")
        measurement_hist_by_label[label] = []

    gpu_memory = _GPUMemoryRecorder() if backend == "cupy" else None
    measurement_hist_by_label["step_seconds"] = []
    if gpu_memory is not None:
        measurement_hist_by_label.update(gpu_peak_gib=[], gpu_used_gib=[], gpu_pool_gib=[])

    times: list[float] = [evolve_times[0]]

    # Reusable "compute each site operator EV, energy, and norm then append to each buffer" routine
    def measure(step_seconds: float = np.nan, gpu_peak_gib: float = np.nan) -> dict[str, complex]:
        vals = compute_site_op_expect_vals(tns, site_ops)
        vals["step_seconds"] = step_seconds
        if gpu_memory is not None:
            vals.update(gpu_peak_gib=gpu_peak_gib, gpu_used_gib=gpu_memory.used_gib(), gpu_pool_gib=gpu_memory.pool_gib())
        vals["energy"] = complex(awa_child_env_by_site[root].item())
        vals["norm"] = float(array_module(tns.site_tensors[root]).linalg.norm(tns.site_tensors[root]).item())
        vals.update({f"phys_dim_{site}": tns.site_tensors[site].shape[-1] for site in sites_to_record_phys_dims})
        for label, value in vals.items():
            measurement_hist_by_label[label].append(value)
        return vals

    # Store t=0 measurements ahead of the first sweep (for adaptive_basis_hook)
    latest_measurements = measure()

    schmidt_recorder = _SchmidtRecorder() if schmidt_times else None
    next_schmidt_idx = 0

    def current_run() -> EvolutionRun:
        return EvolutionRun(
            latest_tns=tns,
            tno=tno,
            times=np.asarray(times, dtype=np.float64),
            measurements_by_label={label: np.asarray(vals) for label, vals in measurement_hist_by_label.items()},
            schmidt_hist=None if schmidt_recorder is None else schmidt_recorder.hist(),
        )

    # Each loop uses the latest sample to prepare the state, then advances one step.
    step_durations: deque[float] = deque(maxlen=40)
    total_steps = len(evolve_times) - 1
    for step, (current_time, next_time) in enumerate(zip(evolve_times, evolve_times[1:]), start=1):
        step_started = perf_counter()
        # Basis changes invalidate the measurement operators; zero-padded physical axes preserve the gauge and envs.
        # Zero-padded bonds break the isometries, so they need canonicalizing (giving 1TDVP the new directions) and fresh envs.
        chi_by_bond = tns.chi_by_bond
        if adaptive_basis_hook is not None and adaptive_basis_hook(tns, tno, latest_measurements):
            validate_tns_tno_compatibility(tns, tno)
            site_ops = _resolve_site_ops(site_ops, backend, tns.phys_dim_by_site)
            _validate_site_ops(tns, site_ops)
            if tns.chi_by_bond != chi_by_bond:
                tns.canonicalize()
                awa_child_env_by_site = _compute_awa_child_envs(tns, tno)

        # Propagate to next time and update diagnostics
        record_schmidt = next_schmidt_idx < len(schmidt_times) and np.isclose(next_time, schmidt_times[next_schmidt_idx], rtol=1e-12, atol=1e-12)

        dt = next_time - current_time
        if imaginary_time:
            dt *= -1.0j

        if update_tdep_ham is not None:
            set_ham_time((current_time + next_time) / 2.0)
            awa_child_env_by_site = _compute_awa_child_envs(tns, tno)

        track_peak = gpu_memory is not None and gpu_peak_every > 0 and step % gpu_peak_every == 0
        with gpu_memory.track_peak() if track_peak else nullcontext():
            tns, awa_child_env_by_site = sweep(
                tns, tno, dt, awa_child_env_by_site=awa_child_env_by_site, on_bond_return=partial(schmidt_recorder.record, next_time) if record_schmidt else None, term_counts=term_counts
            )
        gpu_peak_gib = gpu_memory.peak_gib() if track_peak else np.nan

        if record_schmidt:
            next_schmidt_idx += 1
        if normalize_after_step:
            norm_factor = tns.normalize()
            awa_child_env_by_site[root] = awa_child_env_by_site[root] / norm_factor**2

        if update_tdep_ham is not None:
            set_ham_time(next_time)
            awa_child_env_by_site = _compute_awa_child_envs(tns, tno)
        times.append(next_time)
        latest_measurements = measure(perf_counter() - step_started, gpu_peak_gib)

        # Update EvolutionRun when after step hook needs it
        if after_step_hook is not None and (after_step_hook_time_set is None or next_time in after_step_hook_time_set):
            after_step_hook(current_run())

        if show_progress:
            step_durations.append(perf_counter() - step_started)
            remaining_seconds = (total_steps - step) * (sum(step_durations) / len(step_durations))
            remaining_hours, remainder = divmod(int(round(remaining_seconds)), 3600)
            remaining_minutes, remaining_seconds = divmod(remainder, 60)
            print(f"{step}/{total_steps}, t = {next_time:.3f}, ΔT = {step_durations[-1]:.6f}, remaining: {remaining_hours:02d}:{remaining_minutes:02d}:{remaining_seconds:02d}", flush=True)

    return current_run()
