import re
from dataclasses import dataclass
from functools import cached_property

from chain_mapping.chain_coeffs.coefficients import ChainCoeffs
from treetn.networks.topology import Site

_BATH_SITE = re.compile(r"bath_(.+)_([0-9]+)")
_ROUTER_PREFIX = "router_"


def bath_site(anchor: str, idx: int) -> str:
    """Name of chain site 'idx' (0 at the chain entry) on the chain anchored at 'anchor'."""
    return f"bath_{anchor}_{idx}"


def parse_bath_site(site: str) -> tuple[str, int] | None:
    """Return (anchor, idx) for a bath_site name, otherwise None."""
    match = _BATH_SITE.fullmatch(site)
    return None if match is None else (match.group(1), int(match.group(2)))


def router_site(name: str) -> str:
    return f"{_ROUTER_PREFIX}{name}"


def is_router_site(site: str) -> bool:
    return site.startswith(_ROUTER_PREFIX)


@dataclass(frozen=True)
class ChainBranch:
    """One bath chain placed in the tree.

    'fock_dims' sets the branch length; 'coeffs' is truncated to it.
    'sites' run from the chain entry (attached to 'parent') to the tail.
    'fock_dims' are the configured physical dimensions and 'chi_dims' the requested bond dimensions, one per site, starting with the parent bond.
    """

    coeffs: ChainCoeffs
    parent: Site
    fock_dims: tuple[int, ...]
    chi_dims: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.fock_dims:
            raise ValueError("fock_dims must be non-empty.")
        if len(self.fock_dims) != len(self.chi_dims):
            raise ValueError(f"fock_dims and chi_dims must have the same length; got {len(self.fock_dims)} and {len(self.chi_dims)}.")
        object.__setattr__(self, "coeffs", self.coeffs.truncate(len(self.fock_dims)))

    @property
    def anchor(self) -> str:
        return self.coeffs.anchor

    @cached_property
    def sites(self) -> tuple[Site, ...]:
        return tuple(bath_site(self.anchor, i) for i in range(len(self.fock_dims)))

    def bonds(self) -> tuple[tuple[Site, Site], ...]:
        """Return directed parent-to-child bonds for this branch. With parent="p" and sites=("a", "b", "c"), returns: (("p", "a"), ("a", "b"), ("b", "c"))"""
        sites = (self.parent, *self.sites)
        return tuple(zip(sites[:-1], sites[1:], strict=True))

    def requested_chi_by_bond(self) -> dict[tuple[Site, Site], int]:
        return dict(zip(self.bonds(), self.chi_dims, strict=True))


__all__ = ["ChainBranch", "bath_site", "is_router_site", "parse_bath_site", "router_site"]
