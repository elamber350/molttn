from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from treetn import SiteOp, TreeTNO, TreeTNS, TreeTopology, compute_site_op_expect_vals
from treetn.algorithms.tree1tdvp import sweep
from treetn.backend import to_numpy
from treetn.networks import BandedTensor, load_tree_tno, save_tree_tno, tno_tensors_equal
from treetn.networks.sparse_tno import _sparse_form_for_site
from treetn.networks.sparse_tno.banded import _apply_banded_site_effective_ham, _compute_banded_awa_env_toward_child, _compute_banded_awa_env_toward_parent

try:
    import cupy

    _HAS_CUPY = int(cupy.cuda.runtime.getDeviceCount()) > 0
except Exception:
    _HAS_CUPY = False

BACKENDS = ["numpy", pytest.param("cupy", marks=[pytest.mark.gpu, pytest.mark.skipif(not _HAS_CUPY, reason="CuPy unavailable")])]


def _xp(backend: str):
    return cupy if backend == "cupy" else np


def _complex(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def _bosonic_chain_w(d: int, *, freq: float, hopping: float | None) -> np.ndarray:
    """Harmonic-chain TNO tensor with rows/cols (identity, b^dagger, b, local energy)."""
    b = np.diag(np.sqrt(np.arange(1, d)), 1).astype(np.complex128)
    ident, n = np.eye(d, dtype=np.complex128), np.diag(np.arange(d)).astype(np.complex128)
    tensor = np.zeros((4, 1 if hopping is None else 4, d, d), dtype=np.complex128)
    tensor[0, 0], tensor[1, 0], tensor[2, 0], tensor[3, 0] = ident, b.conj().T, b, freq * n
    if hopping is not None:
        tensor[3, 1], tensor[3, 2], tensor[3, 3] = hopping * b, hopping * b.conj().T, ident
    return tensor if hopping is not None else tensor[:, 0]


def _bosonic_chain_problem(xp, *, spin_root: bool) -> tuple[TreeTNS, TreeTNO]:
    sites = ("sys", "b0", "b1", "b2") if spin_root else ("b0", "b1", "b2")
    topology = TreeTopology.from_bonds(sites=sites, bonds=tuple(zip(sites, sites[1:])), root=sites[0])
    d, rng = 6, np.random.default_rng(2)
    sz, sx = np.diag([1.0, -1.0]).astype(np.complex128), np.array([[0, 1], [1, 0]], dtype=np.complex128)
    root = np.zeros((1, 4, 2, 2), dtype=np.complex128)
    root[0, 0], root[0, 1], root[0, 2], root[0, 3] = 0.3 * sz, 0.2 * sx, 0.2 * sx, np.eye(2)
    w_tensors = {"sys": root, "b0": _bosonic_chain_w(d, freq=1.0, hopping=0.4), "b1": _bosonic_chain_w(d, freq=0.8, hopping=0.3), "b2": _bosonic_chain_w(d, freq=0.6, hopping=None)}
    a_shapes = {"sys": (1, 2, 2), "b0": (2, 4, d), "b1": (4, 3, d), "b2": (3, d)}
    if not spin_root:
        del w_tensors["sys"], a_shapes["sys"]
        w_tensors["b0"], a_shapes["b0"] = w_tensors["b0"][3:4], (1, 4, d)
    tns = TreeTNS(topology=topology, site_tensors={site: xp.asarray(_complex(rng, *shape)) for site, shape in a_shapes.items()})
    return tns, TreeTNO(topology=topology, site_tensors={site: xp.asarray(w) for site, w in w_tensors.items()})


def _banded_tno(tno: TreeTNO, backend: str) -> TreeTNO:
    return TreeTNO(tno.topology, {site: w if site == "sys" else BandedTensor.from_dense(to_numpy(w)).to_backend(backend) for site, w in tno.site_tensors.items()})


def test_banded_tensor_round_trip_equality_and_sparse_dispatch() -> None:
    rng = np.random.default_rng(0)
    d = 7
    w = np.zeros((2, 3, d, d), dtype=np.complex128)
    for offset in (-1, 0, 2):
        for p in range(2):
            for q in range(3):
                w[p, q] += np.diag(_complex(rng, d - abs(offset)), offset)
    banded = BandedTensor.from_dense(w)
    assert banded.offsets == (-1, 0, 2) and banded.shape == w.shape
    np.testing.assert_array_equal(banded.todense(), w)
    assert tno_tensors_equal(banded, w) and tno_tensors_equal(banded, banded.copy()) and not tno_tensors_equal(banded, 2 * w)

    _, tno = _bosonic_chain_problem(np, spin_root=True)
    btno = _banded_tno(tno, "numpy")
    assert all(_sparse_form_for_site(tno, site) is None for site in ("sys", "b0", "b1", "b2"))
    assert all(_sparse_form_for_site(btno, site) is btno.site_tensors[site] for site in ("b0", "b1", "b2"))


@pytest.mark.parametrize("backend", BACKENDS)
def test_banded_contractions_match_dense_einsum(backend: str) -> None:
    xp, rng = _xp(backend), np.random.default_rng(1)
    big_p, x, d, w_p, w_c = 5, 4, 9, 3, 4
    w = np.zeros((w_p, w_c, d, d), dtype=np.complex128)
    for offset in (-2, -1, 0, 1):
        for p in range(w_p):
            for q in range(w_c):
                w[p, q] += np.diag(_complex(rng, d - abs(offset)), offset)
    a, parent_env, child_env = (xp.asarray(_complex(rng, *shape)) for shape in ((big_p, x, d), (big_p, w_p, big_p), (x, w_c, x)))
    w_dev = xp.asarray(w)
    banded = BandedTensor.from_dense(w_dev)

    dense_matvec = xp.einsum("Apa,pqOI,abI,Bqb->ABO", parent_env, w_dev, a, child_env)
    dense_up = xp.einsum("ABO,pqOI,abI,Bqb->Apa", a.conj(), w_dev, a, child_env)
    dense_down = xp.einsum("ABO,pqOI,abI,Apa->Bqb", a.conj(), w_dev, a, parent_env)
    np.testing.assert_allclose(to_numpy(_apply_banded_site_effective_ham(parent_env, child_env, banded, a)), to_numpy(dense_matvec), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(to_numpy(_compute_banded_awa_env_toward_parent(child_env, banded, a)), to_numpy(dense_up), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(to_numpy(_compute_banded_awa_env_toward_child(parent_env, banded, a)), to_numpy(dense_down), rtol=1e-12, atol=1e-12)

    w_leaf, a_leaf = w_dev[:, 0], a[:, 0]
    banded_leaf = BandedTensor.from_dense(w_leaf)
    dense_leaf_matvec = xp.einsum("Apa,pOI,aI->AO", parent_env, w_leaf, a_leaf)
    dense_leaf_up = xp.einsum("AO,pOI,aI->Apa", a_leaf.conj(), w_leaf, a_leaf)
    np.testing.assert_allclose(to_numpy(_apply_banded_site_effective_ham(parent_env, None, banded_leaf, a_leaf)), to_numpy(dense_leaf_matvec), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(to_numpy(_compute_banded_awa_env_toward_parent(None, banded_leaf, a_leaf)), to_numpy(dense_leaf_up), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "backend,spin_root",
    [("numpy", True), ("numpy", False), pytest.param("cupy", True, marks=[pytest.mark.gpu, pytest.mark.skipif(not _HAS_CUPY, reason="CuPy unavailable")])],
)
def test_sweep_with_banded_tno_matches_dense(backend: str, spin_root: bool) -> None:
    tns, tno = _bosonic_chain_problem(_xp(backend), spin_root=spin_root)
    banded_tns, _ = sweep(TreeTNS(topology=tns.topology, site_tensors=dict(tns.site_tensors)), _banded_tno(tno, backend), 0.1)
    dense_tns, _ = sweep(TreeTNS(topology=tns.topology, site_tensors=dict(tns.site_tensors)), tno, 0.1)
    for site in tns.topology.sites:
        np.testing.assert_allclose(to_numpy(banded_tns.site_tensors[site]), to_numpy(dense_tns.site_tensors[site]), rtol=1e-12, atol=1e-13)


def test_banded_tno_round_trips_through_hdf5(tmp_path: Path) -> None:
    _, tno = _bosonic_chain_problem(np, spin_root=True)
    banded = _banded_tno(tno, "numpy")
    save_tree_tno(banded, tmp_path / "tno.h5")
    loaded = load_tree_tno(tmp_path / "tno.h5")
    assert isinstance(loaded.site_tensors["b2"], BandedTensor) and not isinstance(loaded.site_tensors["sys"], BandedTensor)
    assert all(tno_tensors_equal(loaded.site_tensors[site], w) for site, w in banded.site_tensors.items())


def test_diagonal_site_ops_match_dense_matrices() -> None:
    tns, _ = _bosonic_chain_problem(np, spin_root=True)
    d = tns.site_tensors["b2"].shape[-1]
    weights = np.arange(d, dtype=np.complex128) ** 2 - 1.5j
    dense = {site: compute_site_op_expect_vals(tns, [SiteOp(label="x", site=site, matrix=np.diag(weights))])["x"] for site in ("b0", "b1", "b2")}
    single = compute_site_op_expect_vals(tns, [SiteOp(label="diag", site="b2", matrix=weights)])
    pair = compute_site_op_expect_vals(tns, [SiteOp(label="a", site="b1", matrix=weights), SiteOp(label="b", site="b1", matrix=2 * weights)])
    mixed = compute_site_op_expect_vals(tns, [SiteOp(label="diag", site="b0", matrix=weights), SiteOp(label="dense", site="b0", matrix=np.diag(weights))])
    np.testing.assert_allclose(single["diag"], dense["b2"], rtol=1e-13)
    np.testing.assert_allclose([pair["a"], pair["b"]], [dense["b1"], 2 * dense["b1"]], rtol=1e-13)
    np.testing.assert_allclose([mixed["diag"], mixed["dense"]], [dense["b0"], dense["b0"]], rtol=1e-13)
