"""Optimized boson basis (OBB) for chain sites.

Each selected chain site 's' is split into a virtual backbone node 'obb_<s>' (physical dimension one), which takes the site's
place in the chain, and a leaf that keeps the name 's', its Fock space, observables and Fock growth. The backbone-leaf bond is the
site's optimized local basis: 1TDVP updates it like any other bond, and its dimension follows the Fock dimension up to the site's
OBB dimension. TTNConfig.obb_len_by_coord and TTNConfig.obb_dim_prof_by_coord select the split sites and their OBB dimensions.

A chain TNO tensor is W[p, q, O, I] = sum_r C[p, q, r] B_r[O, I] with B = (1, b, b^dag, n) (tno.py), so the backbone
carries C (with a unit physical leg) and the leaf carries B.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from treetn.networks import TreeTNO, TreeTNS, zero_pad_tensor_axis
from treetn.networks.topology import Site, TreeTopology

_PREFIX = "obb_"


def backbone_site(site: Site) -> Site:
    return f"{_PREFIX}{site}"


def is_backbone_site(site: Site) -> bool:
    return str(site).startswith(_PREFIX)


def backbone_tno_tensor(core: np.ndarray) -> np.ndarray:
    """Attach unit physical axes to a chain site's TNO core C[..., r] for an OBB backbone node."""
    return core.reshape(core.shape + (1, 1))


@dataclass(frozen=True)
class OBBLayout:
    topology: TreeTopology
    obb_dim_by_leaf: Mapping[Site, int]

    @property
    def leaf_sites(self) -> tuple[Site, ...]:
        return tuple(self.obb_dim_by_leaf)

    def leaf_bond(self, leaf: Site) -> tuple[Site, Site]:
        return backbone_site(leaf), leaf


def split_topology(topology: TreeTopology, leaves: tuple[Site, ...]) -> TreeTopology:
    rename = {site: backbone_site(site) for site in leaves}
    r = lambda site: rename.get(site, site)  # noqa: E731
    sites = [r(site) for site in topology.sites] + list(leaves)
    bonds = [(r(parent), r(child)) for parent, child in topology.bonds()] + [(rename[site], site) for site in leaves]
    child_order = {r(site): [r(child) for child in topology.children_of(site)] + ([site] if site in rename else []) for site in topology.sites}
    return TreeTopology.from_bonds(sites=sites, bonds=bonds, root=topology.root, child_order_by_site=child_order)


def split_requested_chi(requested: Mapping[tuple[Site, Site], int], layout: OBBLayout) -> dict[tuple[Site, Site], int]:
    rename = {site: backbone_site(site) for site in layout.leaf_sites}
    out = {(rename.get(p, p), rename.get(c, c)): chi for (p, c), chi in requested.items()}
    out.update({layout.leaf_bond(site): dim for site, dim in layout.obb_dim_by_leaf.items()})
    return out


def make_leaf_bond_hook(layout: OBBLayout):
    """Before-step hook: grow each leaf bond to min(OBB dimension, Fock dimension) with zero padding (evolve recanonicalizes); never shrinks a bond."""

    def grow(tns: TreeTNS, tno: TreeTNO, measurements: dict[str, complex]) -> bool:
        grown = False
        for leaf in layout.leaf_sites:
            backbone = backbone_site(leaf)
            tensor = tns.site_tensors[leaf]
            target = min(layout.obb_dim_by_leaf[leaf], tensor.shape[-1])
            if tensor.shape[0] < target:
                tns.site_tensors[leaf] = zero_pad_tensor_axis(tensor, axis=0, new_dim=target)
                axis = layout.topology.child_axis_index(backbone, leaf)  # tensor axis (parent axis is 0)
                tns.site_tensors[backbone] = zero_pad_tensor_axis(tns.site_tensors[backbone], axis=axis, new_dim=target)
                grown = True
        return grown

    return grow


__all__ = ["OBBLayout", "backbone_site", "backbone_tno_tensor", "is_backbone_site", "make_leaf_bond_hook", "split_requested_chi", "split_topology"]
