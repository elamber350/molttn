import re
from functools import partial

import numpy as np

from treetn import validate
from treetn.networks import SiteOp
from treetn.networks.topology import Site

from .branch import ChainBranch

_FOCK_OCC_PREFIX = "fock_occ_"
_FOCK_OCC_SQ_PREFIX = "fock_occ_sq_"
_FOCK_EDGE_LABEL = re.compile(r"fock_edge_([0-9]+)_(.+)")

# Diagonal bosonic observables used as measurements (SiteOp measures 1D diagonals from the RDM diagonal).


def bosonic_number_diagonal(fock_dim: int) -> np.ndarray:
    return np.arange(fock_dim, dtype=np.complex128)


def bosonic_number_squared_diagonal(fock_dim: int) -> np.ndarray:
    return np.arange(fock_dim, dtype=np.complex128) ** 2


def bosonic_nonvacuum_projector_diagonal(fock_dim: int) -> np.ndarray:
    """Diagonal of 1 - |0><0|."""
    diagonal = np.ones(fock_dim, dtype=np.complex128)
    diagonal[0] = 0.0
    return diagonal


def bosonic_edge_projector_diagonal(fock_dim: int, *, fock_edge_offset: int) -> np.ndarray:
    """Diagonal of the projector onto the state at 'fock_dim - 1 - fock_edge_offset'."""
    if fock_edge_offset >= fock_dim == 1:
        # Inactive chain site; configured dimensions are checked in build_fock_site_ops.
        return np.zeros(1, dtype=np.complex128)
    if fock_edge_offset >= fock_dim:
        raise ValueError(f"fock_edge_offset={fock_edge_offset} must be smaller than the Fock dimension ({fock_dim}).")
    diagonal = np.zeros(fock_dim, dtype=np.complex128)
    diagonal[-1 - fock_edge_offset] = 1.0
    return diagonal


def fock_occ_label(site: Site) -> str:
    return f"{_FOCK_OCC_PREFIX}{site}"


def fock_occ_sq_label(site: Site) -> str:
    return f"{_FOCK_OCC_SQ_PREFIX}{site}"


def fock_edge_label(site: Site, *, fock_edge_offset: int) -> str:
    return f"fock_edge_{fock_edge_offset}_{site}"


def parse_fock_occ_label(label: str) -> Site | None:
    """Return the site of a fock_occ_label, otherwise None."""
    if not label.startswith(_FOCK_OCC_PREFIX) or label.startswith(_FOCK_OCC_SQ_PREFIX):
        return None
    return label.removeprefix(_FOCK_OCC_PREFIX)


def parse_fock_edge_label(label: str) -> tuple[int, Site] | None:
    """Return (fock_edge_offset, site) for a fock_edge_label, otherwise None."""
    match = _FOCK_EDGE_LABEL.fullmatch(label)
    return None if match is None else (int(match.group(1)), match.group(2))


def build_fock_site_ops(branch: ChainBranch, *, fock_edge_offset: int) -> tuple[SiteOp, ...]:
    """Build occupation moments and normalized monitored-state populations for every site of 'branch'."""
    fock_edge_offset = validate(fock_edge_offset, dtype=int, ge=0, name="fock_edge_offset")
    if fock_edge_offset >= min(branch.fock_dims):
        raise ValueError(f"fock_edge_offset={fock_edge_offset} must be smaller than every Fock dimension ({min(branch.fock_dims)}).")
    edge_projector = partial(bosonic_edge_projector_diagonal, fock_edge_offset=fock_edge_offset)
    out: list[SiteOp] = []
    for site, fock_dim in zip(branch.sites, branch.fock_dims, strict=True):
        out.append(SiteOp(label=fock_occ_label(site), site=site, matrix=bosonic_number_diagonal(fock_dim), matrix_factory=bosonic_number_diagonal))
        out.append(SiteOp(label=fock_occ_sq_label(site), site=site, matrix=bosonic_number_squared_diagonal(fock_dim), matrix_factory=bosonic_number_squared_diagonal))
        out.append(
            SiteOp(label=fock_edge_label(site, fock_edge_offset=fock_edge_offset), site=site, matrix=edge_projector(fock_dim), matrix_factory=edge_projector, normalize_expect_vals=True)
        )
    return tuple(out)


__all__ = [
    "bosonic_edge_projector_diagonal",
    "bosonic_nonvacuum_projector_diagonal",
    "bosonic_number_diagonal",
    "bosonic_number_squared_diagonal",
    "build_fock_site_ops",
    "fock_edge_label",
    "fock_occ_label",
    "fock_occ_sq_label",
    "parse_fock_edge_label",
    "parse_fock_occ_label",
]
