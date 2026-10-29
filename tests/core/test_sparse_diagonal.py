from __future__ import annotations

import numpy as np
import pytest

import treetn.networks.effective_hams as effective_hams
import treetn.networks.environments as environments_awa
from treetn import TreeTNO, TreeTNS, TreeTopology
from treetn.algorithms.tree1tdvp import sweep
from treetn.backend import to_numpy
from treetn.networks._sparse_diagonal import _sparse_diagonal_env_toward_child, _sparse_diagonal_env_toward_parent, _sparse_diagonal_form, _sparse_diagonal_site_matvec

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


def test_sparse_diagonal_form_reconstructs_w_and_rejects_dense_w() -> None:
    rng = np.random.default_rng(0)
    d = 7
    w = np.zeros((2, 3, d, d), dtype=np.complex128)
    for offset in (-1, 0, 2):
        for p in range(2):
            for q in range(3):
                w[p, q] += np.diag(_complex(rng, d - abs(offset)), offset)
    sparse_diagonal = _sparse_diagonal_form(w)
    assert sparse_diagonal is not None and sparse_diagonal.offsets == (-1, 0, 2)
    rebuilt = np.zeros_like(w)
    for i, offset in enumerate(sparse_diagonal.offsets):
        for phys_out in range(d):
            if 0 <= phys_out + offset < d:
                rebuilt[:, :, phys_out, phys_out + offset] = sparse_diagonal.diagonals[:, :, i, phys_out]
    np.testing.assert_array_equal(rebuilt, w)
    assert _sparse_diagonal_form(_complex(rng, 2, 3, d, d)) is None


@pytest.mark.parametrize("backend", BACKENDS)
def test_sparse_diagonal_contractions_match_dense_einsum(backend: str) -> None:
    xp, rng = _xp(backend), np.random.default_rng(1)
    big_p, x, d, w_p, w_c = 5, 4, 9, 3, 4
    w = np.zeros((w_p, w_c, d, d), dtype=np.complex128)
    for offset in (-2, -1, 0, 1):
        for p in range(w_p):
            for q in range(w_c):
                w[p, q] += np.diag(_complex(rng, d - abs(offset)), offset)
    a, parent_env, child_env = (xp.asarray(_complex(rng, *shape)) for shape in ((big_p, x, d), (big_p, w_p, big_p), (x, w_c, x)))
    w_dev = xp.asarray(w)
    sparse_diagonal = _sparse_diagonal_form(w_dev)
    assert sparse_diagonal is not None

    dense_matvec = xp.einsum("Apa,pqOI,abI,Bqb->ABO", parent_env, w_dev, a, child_env)
    dense_up = xp.einsum("ABO,pqOI,abI,Bqb->Apa", a.conj(), w_dev, a, child_env)
    dense_down = xp.einsum("ABO,pqOI,abI,Apa->Bqb", a.conj(), w_dev, a, parent_env)

    np.testing.assert_allclose(to_numpy(_sparse_diagonal_site_matvec(parent_env, child_env, sparse_diagonal, a)), to_numpy(dense_matvec), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(to_numpy(_sparse_diagonal_env_toward_parent(child_env, sparse_diagonal, a)), to_numpy(dense_up), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(to_numpy(_sparse_diagonal_env_toward_child(parent_env, sparse_diagonal, a)), to_numpy(dense_down), rtol=1e-12, atol=1e-12)

    w_leaf, a_leaf = w_dev[:, 0], a[:, 0]
    sparse_diagonal_leaf = _sparse_diagonal_form(w_leaf[:, None])
    assert sparse_diagonal_leaf is not None
    dense_leaf_matvec = xp.einsum("Apa,pOI,aI->AO", parent_env, w_leaf, a_leaf)
    dense_leaf_up = xp.einsum("AO,pOI,aI->Apa", a_leaf.conj(), w_leaf, a_leaf)
    np.testing.assert_allclose(to_numpy(_sparse_diagonal_site_matvec(parent_env, None, sparse_diagonal_leaf, a_leaf)), to_numpy(dense_leaf_matvec), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(to_numpy(_sparse_diagonal_env_toward_parent(None, sparse_diagonal_leaf, a_leaf)), to_numpy(dense_leaf_up), rtol=1e-12, atol=1e-12)


def _bosonic_chain_problem(xp, *, spin_root: bool) -> tuple[TreeTNS, TreeTNO]:
    """Spin root followed by a three-site bosonic chain, or the chain alone with b0 as root."""
    sites = ("sys", "b0", "b1", "b2") if spin_root else ("b0", "b1", "b2")
    topology = TreeTopology.from_bonds(sites=sites, bonds=tuple(zip(sites, sites[1:])), root=sites[0])
    d, rng = 6, np.random.default_rng(2)
    sz, sx = np.diag([1.0, -1.0]).astype(np.complex128), np.array([[0, 1], [1, 0]], dtype=np.complex128)
    root = np.zeros((1, 4, 2, 2), dtype=np.complex128)
    root[0, 0], root[0, 1], root[0, 2], root[0, 3] = 0.3 * sz, 0.2 * sx, 0.2 * sx, np.eye(2)
    w_tensors = {
        "sys": root,
        "b0": _bosonic_chain_w(d, freq=1.0, hopping=0.4),
        "b1": _bosonic_chain_w(d, freq=0.8, hopping=0.3),
        "b2": _bosonic_chain_w(d, freq=0.6, hopping=None),
    }
    a_shapes = {"sys": (1, 2, 2), "b0": (2, 4, d), "b1": (4, 3, d), "b2": (3, d)}
    if not spin_root:
        del w_tensors["sys"], a_shapes["sys"]
        w_tensors["b0"], a_shapes["b0"] = w_tensors["b0"][3:4], (1, 4, d)
    tns = TreeTNS(topology=topology, site_tensors={site: xp.asarray(_complex(rng, *shape)) for site, shape in a_shapes.items()})
    return tns, TreeTNO(topology=topology, site_tensors={site: xp.asarray(w) for site, w in w_tensors.items()})


@pytest.mark.parametrize("spin_root", [True, False])
@pytest.mark.parametrize("backend", BACKENDS)
def test_sweep_with_sparse_diagonal_sites_matches_dense(backend: str, spin_root: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    xp = _xp(backend)
    tns, tno = _bosonic_chain_problem(xp, spin_root=spin_root)
    assert all(effective_hams._site_sparse_diagonal_form(tno.topology, tno, site) is not None for site in ("b0", "b1", "b2"))

    sparse_diagonal_tns, _ = sweep(TreeTNS(topology=tns.topology, site_tensors=dict(tns.site_tensors)), tno, 0.1)
    monkeypatch.setattr(effective_hams, "_site_sparse_diagonal_form", lambda *args: None)
    monkeypatch.setattr(environments_awa, "_site_sparse_diagonal_form", lambda *args: None)
    dense_tns, _ = sweep(TreeTNS(topology=tns.topology, site_tensors=dict(tns.site_tensors)), tno, 0.1)

    for site in tns.topology.sites:
        np.testing.assert_allclose(to_numpy(sparse_diagonal_tns.site_tensors[site]), to_numpy(dense_tns.site_tensors[site]), rtol=1e-10, atol=1e-12)
