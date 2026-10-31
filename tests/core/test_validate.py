from __future__ import annotations

import numpy as np
import pytest

from treetn.networks import TreeTNO, TreeTNS, TreeTopology
from treetn.networks._validation import _validate_tree_tno_shapes, _validate_tree_tns_shapes, validate_tns_tno_compatibility


def _small_topology() -> TreeTopology:
    return TreeTopology.from_bonds(
        sites=("root", "leaf"),
        bonds=(("root", "leaf"),),
        root="root",
    )


def _valid_tree_tns() -> TreeTNS:
    topology = _small_topology()
    return TreeTNS(
        topology=topology,
        site_tensors={
            "root": np.ones((1, 1, 2), dtype=np.complex128),
            "leaf": np.ones((1, 2), dtype=np.complex128),
        },
    )


def _valid_tree_tno(*, leaf_phys_dim: int = 2) -> TreeTNO:
    topology = _small_topology()
    return TreeTNO(
        topology=topology,
        site_tensors={
            "root": np.ones((1, 1, 2, 2), dtype=np.complex128),
            "leaf": np.ones((1, leaf_phys_dim, leaf_phys_dim), dtype=np.complex128),
        },
    )


def test_tree_tns_constructor_still_validates_via_post_init() -> None:
    topology = _small_topology()

    with pytest.raises(ValueError, match="Root TreeTNS tensor parent-bond dimension must be 1."):
        TreeTNS(
            topology=topology,
            site_tensors={
                "root": np.ones((2, 1, 2), dtype=np.complex128),
                "leaf": np.ones((1, 2), dtype=np.complex128),
            },
        )


def test_tree_tno_constructor_still_validates_via_post_init() -> None:
    topology = _small_topology()

    with pytest.raises(ValueError, match="Root TreeTNO tensor parent-bond dimension must be 1."):
        TreeTNO(
            topology=topology,
            site_tensors={
                "root": np.ones((2, 1, 2, 2), dtype=np.complex128),
                "leaf": np.ones((1, 2, 2), dtype=np.complex128),
            },
        )


def test_tree_tns_constructor_rejects_missing_site_tensor() -> None:
    topology = _small_topology()

    with pytest.raises(ValueError, match="TreeTNS tensors must be provided for every topology site."):
        TreeTNS(
            topology=topology,
            site_tensors={
                "root": np.ones((1, 1, 2), dtype=np.complex128),
            },
        )


def test_tree_tns_constructor_rejects_extra_site_tensor() -> None:
    topology = _small_topology()

    with pytest.raises(ValueError, match="TreeTNS tensors must be provided for every topology site."):
        TreeTNS(
            topology=topology,
            site_tensors={
                "root": np.ones((1, 1, 2), dtype=np.complex128),
                "leaf": np.ones((1, 2), dtype=np.complex128),
                "extra": np.ones((1, 2), dtype=np.complex128),
            },
        )


def test_tree_tno_constructor_rejects_missing_site_tensor() -> None:
    topology = _small_topology()

    with pytest.raises(ValueError, match="TreeTNO tensors must be provided for every topology site."):
        TreeTNO(
            topology=topology,
            site_tensors={
                "root": np.ones((1, 1, 2, 2), dtype=np.complex128),
            },
        )


def test_tree_tno_constructor_rejects_extra_site_tensor() -> None:
    topology = _small_topology()

    with pytest.raises(ValueError, match="TreeTNO tensors must be provided for every topology site."):
        TreeTNO(
            topology=topology,
            site_tensors={
                "root": np.ones((1, 1, 2, 2), dtype=np.complex128),
                "leaf": np.ones((1, 2, 2), dtype=np.complex128),
                "extra": np.ones((1, 2, 2), dtype=np.complex128),
            },
        )


def test_public_validation_entry_points_accept_valid_objects() -> None:
    tns = _valid_tree_tns()
    tno = _valid_tree_tno()

    _validate_tree_tns_shapes(tns.topology, tns.site_tensors)
    _validate_tree_tno_shapes(tno.topology, tno.site_tensors)
    validate_tns_tno_compatibility(tns, tno)


def test_tree_tns_infers_dimensions_from_tensors() -> None:
    tns = _valid_tree_tns()

    assert tns.phys_dim_by_site == {"root": 2, "leaf": 2}
    assert tns.chi_by_bond == {("root", "leaf"): 1}


def test_tree_tno_infers_dimensions_from_tensors() -> None:
    tno = _valid_tree_tno()

    assert tno.phys_dim_by_site == {"root": 2, "leaf": 2}


def test_tree_topology_child_axis_index_uses_child_order() -> None:
    topology = TreeTopology.from_bonds(
        sites=("root", "a", "b"),
        bonds=(("root", "a"), ("root", "b")),
        root="root",
        child_order_by_site={"root": ("b", "a")},
    )

    assert topology.child_axis_index("root", "b") == 1
    assert topology.child_axis_index("root", "a") == 2

    with pytest.raises(ValueError, match="not in tuple"):
        topology.child_axis_index("root", "c")


def test_tree_topology_traversals_respect_child_order() -> None:
    topology = TreeTopology.from_bonds(
        sites=("root", "a", "b", "a0", "a1", "b0"),
        bonds=(
            ("root", "a"),
            ("root", "b"),
            ("a", "a0"),
            ("a", "a1"),
            ("b", "b0"),
        ),
        root="root",
        child_order_by_site={
            "root": ("b", "a"),
            "a": ("a1", "a0"),
        },
    )

    assert topology.parents_first_sites() == ("root", "b", "b0", "a", "a1", "a0")
    assert topology.subtree_parents_first_sites("a") == ("a", "a1", "a0")
    assert topology.children_first_sites() == ("b0", "b", "a1", "a0", "a", "root")


def test_validate_tns_tno_compatibility_rejects_physical_dimension_mismatch() -> None:
    tns = _valid_tree_tns()
    tno = _valid_tree_tno(leaf_phys_dim=3)

    with pytest.raises(ValueError, match="Physical dimension mismatch at site 'leaf'"):
        validate_tns_tno_compatibility(tns, tno)


def test_tree_tns_constructor_rejects_mismatched_bond_axes() -> None:
    topology = _small_topology()

    with pytest.raises(ValueError) as caught:
        TreeTNS(
            topology=topology,
            site_tensors={
                "root": np.ones((1, 2, 2), dtype=np.complex128),
                "leaf": np.ones((1, 2), dtype=np.complex128),
            },
        )
    message = str(caught.value)
    assert all(detail in message for detail in ("root", "leaf", "2", "1"))


def test_tree_tno_constructor_rejects_nonsquare_physical_axes() -> None:
    topology = _small_topology()

    with pytest.raises(ValueError, match="physical axes.*square"):
        TreeTNO(
            topology=topology,
            site_tensors={
                "root": np.ones((1, 1, 2, 3), dtype=np.complex128),
                "leaf": np.ones((1, 2, 2), dtype=np.complex128),
            },
        )
