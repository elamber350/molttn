from __future__ import annotations

import numpy as np
import pytest

from tests._dense_tree_helpers import dense_state_from_tns
from treetn import TreeTNO, TreeTNS, TreeTopology, embed_chi, evolve
from treetn.algorithms.tree1tdvp import sweep


def _padded_chain_problem() -> tuple[TreeTNS, TreeTNO, np.ndarray]:
    sites = ("s0", "s1", "s2", "s3")
    topology = TreeTopology.from_bonds(sites=sites, bonds=tuple(zip(sites[:-1], sites[1:], strict=True)), root="s0")
    vecs = [np.array(v, dtype=np.complex128) for v in ([1.0, 0.2j], [1.0, 0.3], [1.0, -0.4j], [1.0, 0.1])]
    vecs = [v / np.linalg.norm(v) for v in vecs]
    tns = embed_chi(TreeTNS.from_product_state(topology, dict(zip(sites, vecs, strict=True))), requested_chi_by_bond=dict.fromkeys(topology.bonds(), 2))

    x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    z = np.diag([1.0, -1.0]).astype(np.complex128)
    ops = (x, z, y, z)
    tno = TreeTNO(
        topology=topology,
        site_tensors={
            "s0": ops[0].reshape(1, 1, 2, 2),
            "s1": ops[1].reshape(1, 1, 2, 2),
            "s2": ops[2].reshape(1, 1, 2, 2),
            "s3": ops[3].reshape(1, 2, 2),
        },
    )
    dense = ops[0]
    for op in ops[1:]:
        dense = np.kron(dense, op)
    return tns, tno, dense


@pytest.mark.parametrize("site", ["root", "a", "d"])
def test_canonicalize_preserves_state_and_makes_branches_isometric(site: str) -> None:
    topology = TreeTopology.from_bonds(sites=("root", "a", "b", "c", "d"), bonds=(("root", "a"), ("root", "b"), ("a", "c"), ("a", "d")), root="root")
    rng = np.random.default_rng(42)
    site_tensors = {}
    for current in topology.sites:
        shape = (1 if current == topology.root else 3,) + (3,) * len(topology.children_of(current)) + (2,)
        site_tensors[current] = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(np.prod(shape))
    tns = TreeTNS(topology=topology, site_tensors=site_tensors)
    initial = dense_state_from_tns(tns)

    for target in (site, "d", site):
        assert tns.canonicalize(target) is tns
        np.testing.assert_allclose(dense_state_from_tns(tns), initial, atol=1e-14, rtol=0.0)
        np.testing.assert_allclose(np.linalg.norm(tns.site_tensors[target]), np.linalg.norm(initial), atol=1e-14, rtol=0.0)
        pending = [(target, None)]
        while pending:
            current, toward_center = pending.pop()
            parent = topology.parent_of(current)
            neighbors = topology.children_of(current) + (() if parent is None else (parent,))
            pending.extend((neighbor, current) for neighbor in neighbors if neighbor != toward_center)
            if toward_center is None:
                continue
            axis = 0 if toward_center == parent else topology.child_axis_index(current, toward_center)
            tensor = np.moveaxis(tns.site_tensors[current], axis, -1)
            matrix = tensor.reshape(-1, tensor.shape[-1])
            np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[1]), atol=1e-14, rtol=0.0)


def test_canonicalize_single_site_and_unknown_site_guard() -> None:
    single = TreeTopology.from_bonds(sites=("root",), bonds=(), root="root")
    tns = TreeTNS.from_product_state(single, {"root": np.array([1.0, 0.2j])})
    before = tns.site_tensors["root"].copy()
    assert tns.canonicalize() is tns
    np.testing.assert_array_equal(tns.site_tensors["root"], before)

    with pytest.raises(ValueError, match="Site 'missing' is not in the TreeTNS"):
        tns.canonicalize("missing")
    np.testing.assert_array_equal(tns.site_tensors["root"], before)


@pytest.mark.parametrize("entry_point", ["evolve", "sweep"])
def test_evolution_entry_points_canonicalize_padded_product_state(entry_point: str) -> None:
    tns, tno, dense_ham = _padded_chain_problem()
    initial = dense_state_from_tns(tns)
    dt = 0.03
    exact = np.cos(dt) * initial - 1.0j * np.sin(dt) * dense_ham @ initial

    if entry_point == "evolve":
        latest_tns = evolve(tns, tno, evolve_times=[0.0, dt], site_ops=(), backend="numpy").latest_tns
    else:
        latest_tns = sweep(tns, tno, dt=dt)[0]

    np.testing.assert_allclose(dense_state_from_tns(latest_tns), exact, atol=1e-12, rtol=0.0)
