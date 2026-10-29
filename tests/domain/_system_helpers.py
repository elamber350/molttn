from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from chain_mapping import Bath, ChainCoeffs, save_bath
from molecular_systems import ChainGrowth, ChiProfile, ElectronicSystem, FockGrowth, RouterLayout, TTNConfig
from molecular_systems.lvc.molecules import METHYLENE_BLUE, METHYLENE_BLUE_BLOCKS, PORPHIN, PORPHIN_LAYOUTS

# Site-name prefixes of the methylene blue bath chains.
D1, D2, C = (f"bath_{coord}" for coord in METHYLENE_BLUE.coords)

# Baseline growth settings for tests that enable growth.
CHAIN_GROWTH = ChainGrowth(init_len=5, lrc_prof_cap_frac=0.999, thresh=1e-4, offset=2, step=1)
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


def system_config(*, system, energies, **overrides) -> tuple[ElectronicSystem, TTNConfig]:
    """Replace the molecule's parameters and supply explicit baseline settings for small tests; production config has no defaults."""
    kwargs = dict(
        energies=energies,
        couplings=(0.0,) * len(system.coupling_pairs),
        dipoles=(1.0,) * len(system.states), energy_ref=None,
        router_layout=PORPHIN_LAYOUTS["binary"] if system.name == PORPHIN.name else RouterLayout(), router_chi=None, router_chi_by_router={},
        chain_max_len_by_coord={},
        fock_dim_prof=(4,), fock_dim_prof_by_coord={},
        chi_prof=ChiProfile(8, 2, 0.5, 5.0), chi_prof_by_coord={},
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
        fock_dim_prof=(2,),
        chi_prof=ChiProfile(chi_max=2, chi_min=2, center=0.0, sharpness=6.0),
    )
    kwargs.update(overrides)
    return system_config(**kwargs)


def real_time(prefix: str = "absorption", *, final_time: float = 1.0, dt: float = 1.0) -> dict[str, np.ndarray]:
    return {prefix: np.arange(0.0, final_time + dt, dt)}
