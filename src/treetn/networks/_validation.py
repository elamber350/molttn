from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from ..backend import Array
from .tensor_product_trees import _infer_ttn_chi
from .topology import Site, TreeTopology

if TYPE_CHECKING:
    from .measurements import SiteOp
    from .tensor_product_trees import TreeTNO, TreeTNS


def _validate_site_tensor_keys(topology: TreeTopology, site_tensors: dict[Site, Array], kind: str) -> None:
    if set(site_tensors) != set(topology.sites):
        raise ValueError(f"{kind} tensors must be provided for every topology site.")


def _validate_ttn_shapes(topology: TreeTopology, site_tensors: dict[Site, Array], *, kind: str, phys_rank: int) -> None:
    _validate_site_tensor_keys(topology, site_tensors, kind)

    for site in topology.sites:
        tensor = site_tensors[site]
        z = len(topology.children_of(site))
        expected_rank = 1 + z + phys_rank
        if tensor.ndim != expected_rank:
            raise ValueError(f"{kind} tensor at {site!r} has rank {tensor.ndim}, expected {expected_rank}.")
        if topology.parent_of(site) is None and tensor.shape[0] != 1:
            raise ValueError(f"Root {kind} tensor parent-bond dimension must be 1.")

        if phys_rank == 1:
            phys_dim = tensor.shape[-1]
        else:
            phys_out = tensor.shape[-2]
            phys_in = tensor.shape[-1]
            if phys_out != phys_in:
                raise ValueError(f"{kind} physical axes at {site!r} must be square, got ({phys_out}, {phys_in}).")
            phys_dim = phys_out

        if phys_dim < 1:
            raise ValueError(f"Physical dimension at site {site!r} must be >= 1.")

    _infer_ttn_chi(topology, site_tensors)


def _validate_tree_tns_shapes(topology: TreeTopology, site_tensors: dict[Site, Array]) -> None:
    """Validate site ranks, root axes, physical dimensions, and bonds for an TNS.

    Args:
        topology: Topology associated with the tensors.
        site_tensors: TNS site tensors to validate.
    """
    _validate_ttn_shapes(topology, site_tensors, kind="TreeTNS", phys_rank=1)


def _validate_tree_tno_shapes(topology: TreeTopology, site_tensors: dict[Site, Array]) -> None:
    """Validate site ranks, root axes, physical dimensions, and bonds for an TNO.

    Args:
        topology: Topology associated with the tensors.
        site_tensors: TNO site tensors to validate.
    """
    _validate_ttn_shapes(topology, site_tensors, kind="TreeTNO", phys_rank=2)


def validate_tns_tno_compatibility(tns: "TreeTNS", tno: "TreeTNO") -> None:
    """Validate shared topology, root, child ordering, and physical dimensions.

    Args:
        tns: State whose topology and physical dimensions are checked.
        tno: Operator expected to match the state.
    """
    if set(tns.topology.sites) != set(tno.topology.sites):
        raise ValueError("TreeTNS and TreeTNO must share the same site set.")
    if tns.topology.root != tno.topology.root:
        raise ValueError("TreeTNS and TreeTNO must share the same root.")
    tns_phys_dim_by_site = tns.phys_dim_by_site
    tno_phys_dim_by_site = tno.phys_dim_by_site
    for site in tns.topology.sites:
        if tuple(tns.topology.children_of(site)) != tuple(tno.topology.children_of(site)):
            raise ValueError(f"Child ordering mismatch at site {site!r}.")
        if tns_phys_dim_by_site[site] != tno_phys_dim_by_site[site]:
            raise ValueError(f"Physical dimension mismatch at site {site!r}.")


def _validate_site_op(site_op: "SiteOp", phys_dim_by_site: dict[Site, int]) -> None:
    """Validate a site operator's phys dims against expected phys dims."""

    # Check SiteOp phys dim against the phys dim in the TreeTNS
    expected_dim = phys_dim_by_site[site_op.site]
    if site_op.matrix.shape not in ((expected_dim, expected_dim), (expected_dim,)):
        raise ValueError(f"SiteOp {site_op.label!r} expects a ({expected_dim}, {expected_dim}) matrix or ({expected_dim},) diagonal at site {site_op.site!r}, got {site_op.matrix.shape}.")

    project_onto = site_op.project_onto
    if project_onto is not None and not (project_onto[0] in phys_dim_by_site and 0 <= project_onto[1] < phys_dim_by_site[project_onto[0]]):
        raise ValueError(f"SiteOp {site_op.label!r} has invalid project_onto={project_onto!r}.")


def _validate_site_ops(tns: "TreeTNS", site_ops: Sequence["SiteOp"]) -> None:
    """Loop over _validate_site_op (and reject duplicate SiteOp labels)."""
    phys_dim_by_site = tns.phys_dim_by_site
    seen_labels = set()

    # Run _validate_site_op on each supplied site operator and ensure no duplicate labels
    for site_op in site_ops:
        _validate_site_op(site_op, phys_dim_by_site)
        if site_op.label in seen_labels:
            raise ValueError(f"Duplicate SiteOp label {site_op.label!r}.")
        seen_labels.add(site_op.label)


__all__ = ["validate_tns_tno_compatibility"]
