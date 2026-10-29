import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from chain_mapping.chain_coeffs.io import load_bath
from treetn.networks import SiteOp, TreeTNO, TreeTNS, validate_tns_tno_compatibility

from ..bath_chains.adaptive import ChainGrowth, FockGrowth, Hook, combine_hooks, initial_chain_fock_dims, initial_chain_lengths, make_chain_grow_hook, make_fock_grow_hook
from . import network
from .config import TTNConfig
from .pulses import GaussianPulse, make_pulse_hooks, resolve_pulse
from .results import AIEResumeData, load_aie_resume_data
from .system import ElectronicSystem


@dataclass(frozen=True)
class AIEInputs:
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


def _check_resume(resume: AIEResumeData, system: ElectronicSystem, resume_mode: str) -> None:
    """Reject a saved run from another model, mode, dipoles or energy reference, or with an inconsistent TNS and TNO."""
    metadata = resume.metadata
    if not np.array_equal(metadata["dipoles"], system.dipoles):
        raise ValueError("Resume dipoles differ from the configuration.")
    if "model" in metadata and str(metadata["model"]) != system.name:
        raise ValueError(f"Cannot resume {system.name} run from a checkpoint with model={str(metadata['model'])!r}.")
    if "run_mode" in metadata and str(metadata["run_mode"]) != resume_mode:
        raise ValueError(f"Cannot resume {resume_mode} from a checkpoint with run_mode={str(metadata['run_mode'])!r}.")
    if not np.isclose(float(metadata["energy_ref"]), system.frame_energy, rtol=0.0, atol=1e-14):
        raise ValueError("Resume energy reference differs from the configuration.")
    validate_tns_tno_compatibility(resume.evolution.latest_tns, resume.evolution.tno)


def _check_resume_tno(stored: TreeTNO, tno: TreeTNO, restore_static_ham: Callable[[TreeTNO], None] | None) -> None:
    """Reject a saved Hamiltonian that differs from the rebuilt static one; make_pulse_hooks checks the driven blocks."""
    if restore_static_ham is not None:
        stored = TreeTNO(stored.topology, {site: tensor.copy() for site, tensor in stored.site_tensors.items()})
        restore_static_ham(stored)
    if stored.topology != tno.topology or any(
        stored.site_tensors[site].shape != tensor.shape or not np.array_equal(stored.site_tensors[site], tensor) for site, tensor in tno.site_tensors.items()
    ):
        raise ValueError("Resume Hamiltonian/topology differs from the current coefficients and configuration.")


def build_aie_inputs(
    system: ElectronicSystem,
    bath_path: str | Path,
    *,
    ttn_config: TTNConfig,
    temp_K: float,
    chain_growth: ChainGrowth | None,
    fock_growth: FockGrowth | None,
    pulse: GaussianPulse | None,
    resume_path: str | Path | None,
    resume_mode: str,
) -> AIEInputs:
    """Load the bath and optional resume file, then build the TNS, TNO, observables, bond dimensions and hooks."""
    bath_path = Path(bath_path).expanduser().resolve()
    bath = load_bath(bath_path, temp_K=temp_K)
    resume = load_aie_resume_data(resume_path) if resume_path is not None else None
    if resume is not None:
        _check_resume(resume, system, resume_mode)
    net = network.resolve_network(system, bath, ttn_config=ttn_config)
    branches = net.branches
    phys_dim_by_site = None
    if chain_growth is not None and resume is None:
        lengths = initial_chain_lengths(branches, chain_init_len=chain_growth.init_len, lrc_prof_cap_frac=chain_growth.lrc_prof_cap_frac)
        phys_dim_by_site = initial_chain_fock_dims(branches, lengths)
        for branch in branches:
            print(f"Initial chain length {branch.anchor}: {lengths[branch.anchor]} active / {len(branch.sites)} maximum sites", flush=True)
    tns = resume.evolution.latest_tns if resume is not None else network.build_initial_tns(net, phys_dim_by_site=phys_dim_by_site)
    if pulse is not None and resume is None:
        tns.site_tensors[network.SYS_SITE][...] = 0.0
        tns.site_tensors[network.SYS_SITE][..., 0] = 1.0
    tno = network.build_tno(net, phys_dim_by_site=tns.phys_dim_by_site)
    factories = network.bath_mpo_factories(net)
    requested_chi_by_bond = network.build_requested_chi(net)
    chain_hook = min_dim_by_site = None
    if chain_growth is not None:
        min_dim_by_site = {site: dim for branch in branches for site, dim in zip(branch.sites, branch.fock_dims)}
        chain_hook = make_chain_grow_hook(branches, factories, chain_growth, requested_chi_by_bond=requested_chi_by_bond)
    adaptive_basis_hook = combine_hooks(make_fock_grow_hook(factories, fock_growth, min_dim_by_site=min_dim_by_site), chain_hook)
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
    return AIEInputs(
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
