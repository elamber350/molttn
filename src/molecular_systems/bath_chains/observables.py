import re
from functools import partial

from treetn import validate
from treetn.networks import SiteOp
from treetn.networks.topology import Site

from .layout import ChainBranch
from .operators import bosonic_edge_projector, bosonic_number, bosonic_number_squared

_FOCK_OCC_PREFIX = "fock_occ_"
_FOCK_OCC_SQ_PREFIX = "fock_occ_sq_"
_FOCK_EDGE_LABEL = re.compile(r"fock_edge_([0-9]+)_(.+)")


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
    edge_projector = partial(bosonic_edge_projector, fock_edge_offset=fock_edge_offset)
    out: list[SiteOp] = []
    for site, fock_dim in zip(branch.sites, branch.fock_dims, strict=True):
        out.append(SiteOp(label=fock_occ_label(site), site=site, matrix=bosonic_number(fock_dim), matrix_factory=bosonic_number))
        out.append(SiteOp(label=fock_occ_sq_label(site), site=site, matrix=bosonic_number_squared(fock_dim), matrix_factory=bosonic_number_squared))
        out.append(
            SiteOp(label=fock_edge_label(site, fock_edge_offset=fock_edge_offset), site=site, matrix=edge_projector(fock_dim), matrix_factory=edge_projector, normalize_expect_vals=True)
        )
    return tuple(out)


__all__ = [
    "build_fock_site_ops",
    "fock_edge_label",
    "fock_occ_label",
    "fock_occ_sq_label",
    "parse_fock_edge_label",
    "parse_fock_occ_label",
]
