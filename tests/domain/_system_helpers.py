from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from _molecules import METHYLENE_BLUE, METHYLENE_BLUE_BLOCKS, PORPHIN, PORPHIN_BLOCKS, PORPHIN_LAYOUTS

from chain_mapping import Bath, ChainCoeffs, save_bath
from molecular_systems import ChainGrowth, ChiProfile, ElectronicSystem, FockGrowth, RouterLayout, TTNConfig, run_lvc_aie
from treetn.dynamics.evolve import STEP_DIAGNOSTIC_LABELS

# Site-name prefixes of the methylene blue bath chains.
D1, D2, C = (f"bath_{coord}" for coord in METHYLENE_BLUE.coords)

# Baseline growth settings for tests that enable growth.
CHAIN_GROWTH = ChainGrowth(init_len=5, lrc_tail_tol=1e-3, thresh=1e-4, offset=2, step=1)
FOCK_GROWTH = FockGrowth(thresh=1e-8, offset=0, step=1)
NO_GROWTH = dict(chain_growth=None, fock_growth=None)


def _chain(anchor: str, e0: float, t0: float, step: float, n: int, lrc_profs: tuple[np.ndarray, ...] = (), lrc_coords: tuple[str, ...] = (), *, temp_K: float) -> ChainCoeffs:
    e = np.linspace(e0, e0 + 0.1 * (n - 1), n)
    t = np.concatenate(([t0], np.linspace(step, step * max(n - 1, 1), n - 1)))
    return ChainCoeffs(anchor, e, t, lrc_profs, lrc_coords=lrc_coords, temp_K=temp_K, gauge="symmetric")


def methylene_blue_coeffs(*, chain_len: int = 1, temp_K: float = 0.0) -> Bath:
    """Symmetric-gauge methylene blue coefficients with one long-range coupling prof per tuning chain."""
    n = chain_len
    chains = (
        _chain("D1", 1.0, 0.11, 0.05, n, (np.linspace(0.01, 0.01 * n, n),), ("D2",), temp_K=temp_K),
        _chain("D2", 2.0, 0.22, 0.04, n, (np.linspace(0.02, 0.02 * n, n),), ("D1",), temp_K=temp_K),
        _chain("D1_D2", 3.0, 0.33, 0.03, n, temp_K=temp_K),
    )
    return Bath(chains, correlation_blocks=METHYLENE_BLUE_BLOCKS)


def write_methylene_blue_coeffs(path: Path, *, chain_len: int = 1, temp_K: float = 0.0) -> Path:
    return save_bath(methylene_blue_coeffs(chain_len=chain_len, temp_K=temp_K), path, overwrite=True)


def small_methylene_blue_coeffs() -> Bath:
    return Bath(
        (
            ChainCoeffs("D1", [0.3, 0.5], [0.04, 0.07], ([0.02, -0.03],), lrc_coords=("D2",), temp_K=0.0),
            ChainCoeffs("D2", [0.35], [0.05], temp_K=0.0),
            ChainCoeffs("D1_D2", [0.4], [0.06], temp_K=0.0),
        ),
        correlation_blocks=METHYLENE_BLUE_BLOCKS,
    )


def small_porphin_coeffs() -> Bath:
    return Bath(
        (
            ChainCoeffs("Qx", [0.3, 0.5], [0.04, 0.07], ([0.02, -0.03], [0.0, 0.0]), lrc_coords=("By", "Qy_By"), temp_K=0.0),
            ChainCoeffs("Bx_By", [0.4], [0.06], ([-0.04],), lrc_coords=("Qx_Qy",), temp_K=0.0),
            ChainCoeffs("Qx_Bx", [0.2], [0.03], temp_K=0.0),
        ),
        correlation_blocks=PORPHIN_BLOCKS,
    )


def system_config(*, system, energies, **overrides) -> tuple[ElectronicSystem, TTNConfig]:
    """Replace the molecule's parameters and supply explicit baseline settings for small tests; production config has no defaults."""
    kwargs = dict(
        energies=energies,
        couplings=(0.0,) * len(system.coupling_pairs),
        dipoles=(1.0,) * len(system.states),
        energy_ref=None,
        router_layout=PORPHIN_LAYOUTS["binary"] if system.name == PORPHIN.name else RouterLayout(),
        router_chi_by_router={},
        chain_max_len_by_coord={},
        fock_dim_prof_by_coord={"*": (4,)},
        chi_prof_by_coord={"*": ChiProfile(8, 2, 0.5, 5.0)},
        obb_len_by_coord={},
        obb_dim_prof_by_coord={},
    )
    kwargs.update(overrides)
    system = replace(system, **{name: kwargs.pop(name) for name in ("energies", "couplings", "dipoles", "energy_ref")})
    ttn_config = TTNConfig(**kwargs)
    return system, ttn_config


def methylene_blue_config(*, chain_len: int = 1, **overrides) -> tuple[ElectronicSystem, TTNConfig]:
    kwargs = dict(
        system=METHYLENE_BLUE,
        energies=(0.1, 0.2),
        couplings=(0.01,),
        dipoles=(0.1, 0.2),
        chain_max_len_by_coord=dict.fromkeys(METHYLENE_BLUE.coords, chain_len),
        fock_dim_prof_by_coord={"*": (2,)},
        chi_prof_by_coord={"*": ChiProfile(chi_max=2, chi_min=2, center=0.0, sharpness=6.0)},
    )
    kwargs.update(overrides)
    return system_config(**kwargs)


def molecular_problem(model_name: str, tmp_path: Path):
    path = tmp_path / "coeffs.h5"
    if model_name == "methylene_blue":
        write_methylene_blue_coeffs(path)
        return run_lvc_aie, methylene_blue_config(fock_dim_prof_by_coord={"*": (2,), "D1": (1,)}), path
    setup = system_config(system=PORPHIN, energies=(0.1, 0.2, 0.3, 0.4), router_chi_by_router={"*": 8}, fock_dim_prof_by_coord={"*": (1,)})
    return run_lvc_aie, setup, save_bath(small_porphin_coeffs(), path)


def real_time(prefix: str = "absorption", *, final_time: float = 1.0, dt: float = 1.0) -> dict[str, np.ndarray]:
    return {prefix: np.arange(0.0, final_time + dt, dt)}


def physical_measurements(run) -> dict[str, np.ndarray]:
    """Measurements without the per-step diagnostics (wall time, GPU memory), which differ between otherwise identical runs."""
    return {label: vals for label, vals in run.measurements_by_label.items() if label not in STEP_DIAGNOSTIC_LABELS}
