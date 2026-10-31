from math import prod

from ..backend import Array
from ._tensor_ops import zero_pad_tensor_axis
from .tensor_product_trees import TreeTNS
from .topology import Site


def _cap_chi(tns: TreeTNS, *, requested_chi_by_bond: dict[tuple[Site, Site], int]) -> dict[tuple[Site, Site], int]:
    """
    The max virtual rank of a tree bond is bounded by the total Hilbert subspace dimension on parent and child side cuts.
    This function computes and returns cut-limited embedded virtual dimensions for each TreeTNS bond.
    """

    topology = tns.topology
    phys_dim_by_site = tns.phys_dim_by_site
    subtree_dim_by_site: dict[Site, int] = {}
    for site in topology.children_first_sites():
        subtree_dim_by_site[site] = phys_dim_by_site[site] * prod(subtree_dim_by_site[child] for child in topology.children_of(site))

    total_hilbert_dim = subtree_dim_by_site[topology.root]
    embedded_dim_by_bond: dict[tuple[Site, Site], int] = {}

    for parent, child in topology.bonds():
        dim_child_side = subtree_dim_by_site[child]
        dim_parent_side = total_hilbert_dim // dim_child_side
        requested_chi = requested_chi_by_bond[(parent, child)]
        embedded_dim_by_bond[(parent, child)] = min(requested_chi, dim_child_side, dim_parent_side)

    return embedded_dim_by_bond


def embed_chi(tns: TreeTNS, *, requested_chi_by_bond: dict[tuple[Site, Site], int]) -> TreeTNS:
    """Grow each bond axis of a TreeTNS according to requested_chi_by_bond (consistent with cut-based limits)."""

    embedded_dim_by_bond = _cap_chi(tns, requested_chi_by_bond=requested_chi_by_bond)
    current_dim_by_bond = tns.chi_by_bond

    expanded_tensor_by_site: dict[Site, Array] = {}
    topology = tns.topology
    for site in topology.sites:
        site_tensor = tns.site_tensors[site]

        parent = topology.parent_of(site)
        if parent is not None:
            parent_dim = max(current_dim_by_bond[(parent, site)], embedded_dim_by_bond[(parent, site)])
            site_tensor = zero_pad_tensor_axis(site_tensor, axis=0, new_dim=parent_dim)

        for child_idx, child in enumerate(topology.children_of(site)):
            axis = 1 + child_idx
            child_dim = max(current_dim_by_bond[(site, child)], embedded_dim_by_bond[(site, child)])
            site_tensor = zero_pad_tensor_axis(site_tensor, axis=axis, new_dim=child_dim)

        expanded_tensor_by_site[site] = site_tensor

    return TreeTNS(topology=topology, site_tensors=expanded_tensor_by_site)
