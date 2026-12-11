from __future__ import annotations

import sys

import numpy as np
import pytest

from treetn import TreeTNO, TreeTNS, TreeTopology, embed_chi
from treetn._validation import validate
from treetn.networks import compute_tree_layout, validate_tns_tno_compatibility
from treetn.networks.embedding import _cap_chi


def _small_topology() -> TreeTopology:
    return TreeTopology.from_bonds(sites=("root", "leaf"), bonds=(("root", "leaf"),), root="root")


def test_tree_topology_traversals_and_child_axis_index() -> None:
    topology = TreeTopology.from_bonds(
        sites=("root", "a", "b", "a0", "a1", "b0"),
        bonds=(("root", "a"), ("root", "b"), ("a", "a0"), ("a", "a1"), ("b", "b0")),
        root="root",
        child_order_by_site={"root": ("b", "a"), "a": ("a1", "a0")},
    )
    assert topology.child_axis_index("root", "b") == 1
    assert topology.child_axis_index("root", "a") == 2
    assert topology.parents_first_sites() == ("root", "b", "b0", "a", "a1", "a0")
    assert topology.subtree_parents_first_sites("a") == ("a", "a1", "a0")
    assert topology.children_first_sites() == ("b0", "b", "a1", "a0", "a", "root")
    with pytest.raises(ValueError, match="not in tuple"):
        topology.child_axis_index("root", "c")


def test_tree_tns_and_tno_shape_validation() -> None:
    topology = _small_topology()
    tns = TreeTNS(topology=topology, site_tensors={"root": np.ones((1, 1, 2), dtype=np.complex128), "leaf": np.ones((1, 2), dtype=np.complex128)})
    tno = TreeTNO(topology=topology, site_tensors={"root": np.ones((1, 1, 2, 2), dtype=np.complex128), "leaf": np.ones((1, 2, 2), dtype=np.complex128)})
    assert tns.phys_dim_by_site == {"root": 2, "leaf": 2}
    assert tns.chi_by_bond == {("root", "leaf"): 1}
    assert tno.phys_dim_by_site == {"root": 2, "leaf": 2}
    validate_tns_tno_compatibility(tns, tno)

    with pytest.raises(ValueError, match="Root TreeTNS tensor parent-bond dimension must be 1"):
        TreeTNS(topology=topology, site_tensors={"root": np.ones((2, 1, 2)), "leaf": np.ones((1, 2))})
    with pytest.raises(ValueError, match="Root TreeTNO tensor parent-bond dimension must be 1"):
        TreeTNO(topology=topology, site_tensors={"root": np.ones((2, 1, 2, 2)), "leaf": np.ones((1, 2, 2))})
    with pytest.raises(ValueError, match="every topology site"):
        TreeTNS(topology=topology, site_tensors={"root": np.ones((1, 1, 2))})
    with pytest.raises(ValueError, match="every topology site"):
        TreeTNO(topology=topology, site_tensors={"root": np.ones((1, 1, 2, 2)), "leaf": np.ones((1, 2, 2)), "extra": np.ones((1, 2, 2))})
    with pytest.raises(ValueError, match="root.*leaf"):
        TreeTNS(topology=topology, site_tensors={"root": np.ones((1, 2, 2)), "leaf": np.ones((1, 2))})
    with pytest.raises(ValueError, match="physical axes.*square"):
        TreeTNO(topology=topology, site_tensors={"root": np.ones((1, 1, 2, 3)), "leaf": np.ones((1, 2, 2))})
    mismatched_tno = TreeTNO(topology=topology, site_tensors={"root": np.ones((1, 1, 2, 2)), "leaf": np.ones((1, 3, 3))})
    with pytest.raises(ValueError, match="Physical dimension mismatch at site 'leaf'"):
        validate_tns_tno_compatibility(tns, mismatched_tno)


def test_tree_tns_product_state_copy_normalize_and_local_op() -> None:
    topology = TreeTopology.from_bonds(sites=("root", "branch", "leaf"), bonds=(("root", "branch"), ("root", "leaf")), root="root")
    branch_vec = np.array([3.0, 4.0], dtype=np.complex128)
    tns = TreeTNS.from_product_state(
        topology,
        {"root": np.array([2.0, 0.0], dtype=np.complex128), "branch": branch_vec, "leaf": np.array([1.0], dtype=np.complex128)},
    )
    assert tns.site_tensors["root"].shape == (1, 1, 1, 2)
    assert tns.site_tensors["branch"].shape == (1, 2)
    assert set(tns.chi_by_bond.values()) == {1}
    branch_vec[0] = -1.0
    assert tns.site_tensors["branch"][0, 0] == 3.0

    copied = tns.copy()
    assert copied is not tns and copied.topology is tns.topology
    copied.site_tensors["root"][0, 0, 0, 0] = -9.0
    assert tns.site_tensors["root"][0, 0, 0, 0] == 2.0

    assert tns.normalize() == pytest.approx(10.0)
    np.testing.assert_allclose(tns.site_tensors["root"][0, 0, 0], [0.2, 0.0])

    x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    root_before = tns.site_tensors["root"].copy()
    assert tns.apply_local_operator("branch", x) is tns
    np.testing.assert_array_equal(tns.site_tensors["root"], root_before)
    np.testing.assert_allclose(tns.site_tensors["branch"], [[4.0, 3.0]])

    single = TreeTopology.from_bonds(sites=("root",), bonds=(), root="root")
    with pytest.raises(ValueError, match="zero-norm"):
        TreeTNS(topology=single, site_tensors={"root": np.zeros((1, 2), dtype=np.complex128)}).normalize()
    with pytest.raises(ValueError, match="exactly the topology sites"):
        TreeTNS.from_product_state(single, {})
    with pytest.raises(ValueError, match="must be a vector"):
        TreeTNS.from_product_state(single, {"root": np.ones((1, 2))})
    with pytest.raises(ValueError, match="not in the TreeTNS"):
        tns.apply_local_operator("missing", np.eye(2))
    with pytest.raises(ValueError, match=r"must have shape \(2, 2\)"):
        tns.apply_local_operator("root", np.eye(3))


def test_embed_chi_caps_cuts_respects_explicit_and_preserves_larger() -> None:
    topology = TreeTopology.from_bonds(
        sites=("root", "heavy", "leaf", "heavy_l", "heavy_r"),
        bonds=(("root", "heavy"), ("root", "leaf"), ("heavy", "heavy_l"), ("heavy", "heavy_r")),
        root="root",
    )
    tns = TreeTNS.from_product_state(
        topology,
        {site: np.ones(dim, dtype=np.complex128) for site, dim in (("root", 2), ("heavy", 10), ("leaf", 2), ("heavy_l", 10), ("heavy_r", 10))},
    )
    requested = dict.fromkeys(topology.bonds(), 999)
    chi = _cap_chi(tns, requested_chi_by_bond=requested)
    assert chi == {("root", "heavy"): 4, ("root", "leaf"): 2, ("heavy", "heavy_l"): 10, ("heavy", "heavy_r"): 10}
    embedded = embed_chi(tns, requested_chi_by_bond=requested)
    assert embedded.chi_by_bond == chi
    assert embedded.site_tensors["heavy"].shape == (4, 10, 10, 10)

    # Explicit smaller request caps only that bond; existing larger bonds are never shrunk.
    smaller = embed_chi(tns, requested_chi_by_bond=requested | {("root", "heavy"): 2})
    assert smaller.chi_by_bond[("root", "heavy")] == 2
    preserved = embed_chi(embedded, requested_chi_by_bond=dict.fromkeys(topology.bonds(), 1))
    assert preserved.chi_by_bond == chi
    for site in topology.sites:
        np.testing.assert_array_equal(preserved.site_tensors[site], embedded.site_tensors[site])


def test_compute_tree_layout_preserves_child_order_beyond_recursion_limit() -> None:
    chain = tuple(str(i) for i in range(sys.getrecursionlimit() + 10))
    sites = ("root", "leaf", "fork", "a", "b", *chain)
    topology = TreeTopology.from_bonds(
        sites=reversed(sites),
        bonds=(("root", chain[0]), ("root", "fork"), ("root", "leaf"), ("fork", "b"), ("fork", "a"), *zip(chain, chain[1:])),
        root="root",
        child_order_by_site={"root": ("leaf", "fork", chain[0]), "fork": ("a", "b")},
    )
    positions = compute_tree_layout(topology)
    assert tuple(positions) == sites
    assert (positions["root"], positions["fork"], positions["leaf"], positions["a"], positions["b"]) == ((1.5, 0.0), (1.5, 1.0), (0.0, 1.0), (1.0, 2.0), (2.0, 2.0))
    assert all(positions[site] == (3.0, float(i + 1)) for i, site in enumerate(chain))


def test_numeric_validate_contract() -> None:
    assert type(validate(np.int64(2))) is float and type(validate(2.0, dtype=int)) is int
    assert validate(10**100, dtype=int, ge=10**100) == 10**100
    assert validate(float("inf"), finite=False) == float("inf")
    assert validate(1, ge=1, le=1) == 1
    assert validate([[1, 2], [3, 4]], ndim=2, shape=(None, 2)).shape == (2, 2)

    original = np.arange(8.0)[::2]
    original.flags.writeable = False
    assert not np.shares_memory(validate(original, ndim=1), original)
    viewed = validate(original, ndim=1, copy=False)
    assert np.shares_memory(viewed, original) and not viewed.flags.writeable

    for bad in (True, "2", None, [1, True]):
        with pytest.raises(TypeError):
            validate(bad, ndim=1 if isinstance(bad, list) else 0)
    for bad, kwargs in (
        (1j, {}),
        (float("nan"), {"finite": False}),
        (float("inf"), {}),
        (2.5, {"dtype": int}),
        (np.array([2**63], dtype=np.uint64), {"dtype": int, "ndim": 1}),
        ([1, 2], {}),
        ([[1, 2]], {"ndim": 2, "shape": (2, 1)}),
        (-1, {"ge": 0}),
        (0, {"gt": 0}),
        (1, {"gt": 0, "ge": 0}),
        (1, {"ge": 2, "le": 1}),
    ):
        with pytest.raises(ValueError):
            validate(bad, **kwargs)
