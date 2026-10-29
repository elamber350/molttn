from __future__ import annotations

import numpy as np
import pytest

from tests._dense_tree_helpers import dense_state_from_tns
from treetn import TreeTNO, TreeTNS, TreeTopology, embed_chi, evolve
from treetn.algorithms.tree1tdvp import sweep


def _dense_chain_state(tns: TreeTNS) -> np.ndarray:
    tensors = [tns.site_tensors[site] for site in tns.topology.sites]
    return np.einsum("ai,abj,bck,cl->ijkl", tensors[0][0], tensors[1], tensors[2], tensors[3]).reshape(-1)


def _padded_product_state() -> TreeTNS:
    sites = ("s0", "s1", "s2", "s3")
    topology = TreeTopology.from_bonds(
        sites=sites,
        bonds=tuple(zip(sites[:-1], sites[1:], strict=True)),
        root="s0",
    )
    vectors = [
        np.array([1.0, 0.2j], dtype=np.complex128),
        np.array([1.0, 0.3], dtype=np.complex128),
        np.array([1.0, -0.4j], dtype=np.complex128),
        np.array([1.0, 0.1], dtype=np.complex128),
    ]
    vectors = [vector / np.linalg.norm(vector) for vector in vectors]
    tns = TreeTNS(
        topology=topology,
        site_tensors={
            "s0": vectors[0].reshape(1, 1, 2),
            "s1": vectors[1].reshape(1, 1, 2),
            "s2": vectors[2].reshape(1, 1, 2),
            "s3": vectors[3].reshape(1, 2),
        },
    )
    return embed_chi(
        tns,
        requested_chi_by_bond=dict.fromkeys(topology.bonds(), 2),
    )


def _product_ham(topology: TreeTopology) -> tuple[TreeTNO, np.ndarray]:
    x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    z = np.diag([1.0, -1.0]).astype(np.complex128)
    operators = (x, z, y, z)
    tno = TreeTNO(
        topology=topology,
        site_tensors={
            "s0": operators[0].reshape(1, 1, 2, 2),
            "s1": operators[1].reshape(1, 1, 2, 2),
            "s2": operators[2].reshape(1, 1, 2, 2),
            "s3": operators[3].reshape(1, 2, 2),
        },
    )
    dense = operators[0]
    for operator in operators[1:]:
        dense = np.kron(dense, operator)
    return tno, dense


def test_root_canonicalization_preserves_state_and_makes_subtrees_isometric() -> None:
    tns = _padded_product_state()
    initial = _dense_chain_state(tns)

    tns.canonicalize()

    np.testing.assert_allclose(_dense_chain_state(tns), initial, atol=1e-14, rtol=0.0)
    for site in tns.topology.sites[1:]:
        tensor = tns.site_tensors[site]
        matrix = tensor.reshape(tensor.shape[0], -1)
        np.testing.assert_allclose(
            matrix @ matrix.conj().T,
            np.eye(matrix.shape[0]),
            atol=1e-14,
            rtol=0.0,
        )


@pytest.mark.parametrize("site", [None, "root", "a", "b", "c", "d"])
def test_canonicalize_preserves_state_and_makes_branches_isometric(site: str | None) -> None:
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
        assert tns.topology is topology
        np.testing.assert_allclose(dense_state_from_tns(tns), initial, atol=1e-14, rtol=0.0)
        center = topology.root if target is None else target
        np.testing.assert_allclose(np.linalg.norm(tns.site_tensors[center]), np.linalg.norm(initial), atol=1e-14, rtol=0.0)
        pending = [(center, None)]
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


def test_canonicalize_single_site() -> None:
    topology = TreeTopology.from_bonds(sites=("root",), bonds=(), root="root")
    tns = TreeTNS.from_product_state(topology, {"root": np.array([1.0, 0.2j])})
    initial = tns.site_tensors["root"].copy()
    assert tns.canonicalize() is tns
    np.testing.assert_array_equal(tns.site_tensors["root"], initial)


def test_canonicalize_rejects_unknown_site_without_changing_tensors() -> None:
    tns = _padded_product_state()
    initial = tns.copy()
    with pytest.raises(ValueError, match="Site 'missing' is not in the TreeTNS"):
        tns.canonicalize("missing")
    for site in tns.topology.sites:
        np.testing.assert_array_equal(tns.site_tensors[site], initial.site_tensors[site])


@pytest.mark.parametrize("entry_point", ["evolve", "uncached_sweep"])
def test_evolution_entry_points_canonicalize_padded_product_state(entry_point: str) -> None:
    tns = _padded_product_state()
    tno, dense_ham = _product_ham(tns.topology)
    initial = _dense_chain_state(tns)
    dt = 0.03
    exact = np.cos(dt) * initial - 1.0j * np.sin(dt) * dense_ham @ initial

    if entry_point == "evolve":
        latest_tns = evolve(tns, tno, evolve_times=[0.0, dt], site_ops=(), backend="numpy").latest_tns
    else:
        latest_tns = sweep(tns, tno, dt=dt)[0]

    np.testing.assert_allclose(_dense_chain_state(latest_tns), exact, atol=1e-12, rtol=0.0)
