from __future__ import annotations

import numpy as np
import pytest

import treetn.networks.effective_hams as effective_hams
import treetn.networks.environments as environments_awa
from treetn import TreeTNO, TreeTNS, TreeTopology
from treetn.algorithms.tree1tdvp import sweep
from treetn.backend import to_numpy
from treetn.networks.environments import _ROOT_DUMMY_PARENT
from treetn.networks.sparse_tno import _sparse_form_for_site
from treetn.networks.sparse_tno.fibers import _fiber_form

try:
    import cupy

    _HAS_CUPY = int(cupy.cuda.runtime.getDeviceCount()) > 0
except Exception:
    _HAS_CUPY = False

BACKENDS = ["numpy", pytest.param("cupy", marks=[pytest.mark.gpu, pytest.mark.skipif(not _HAS_CUPY, reason="CuPy unavailable")])]
CHILDREN, RANKS, BONDS, LEAF_D, ROOT_D = ("c0", "c1", "c2"), (4, 3, 5), (5, 4, 3), (3, 4, 2), 3


def _complex(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def _problem(xp, *, cross_term: bool = False) -> tuple[TreeTNS, TreeTNO]:
    """Root with three leaves; each root W block acts on at most one child slot unless 'cross_term'."""
    rng = np.random.default_rng(3)
    topology = TreeTopology.from_bonds(sites=("root", *CHILDREN), bonds=tuple(("root", c) for c in CHILDREN), root="root")
    w_root = np.zeros((1, *RANKS, ROOT_D, ROOT_D), dtype=np.complex128)
    w_root[0, 0, 0, 0] = _complex(rng, ROOT_D, ROOT_D)
    for k, rank in enumerate(RANKS):
        for slot in range(1, rank):
            index = [0, 0, 0, 0]
            index[1 + k] = slot
            w_root[tuple(index)] = _complex(rng, ROOT_D, ROOT_D)
    if cross_term:
        w_root[0, 1, 2, 0] = _complex(rng, ROOT_D, ROOT_D)
    w_tensors = {"root": w_root} | {c: _complex(rng, r, d, d) for c, r, d in zip(CHILDREN, RANKS, LEAF_D)}
    a_tensors = {"root": _complex(rng, 1, *BONDS, ROOT_D)} | {c: _complex(rng, x, d) for c, x, d in zip(CHILDREN, BONDS, LEAF_D)}
    return (
        TreeTNS(topology=topology, site_tensors={s: xp.asarray(t) for s, t in a_tensors.items()}),
        TreeTNO(topology=topology, site_tensors={s: xp.asarray(t) for s, t in w_tensors.items()}),
    )


def _use_dense(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(effective_hams, "_sparse_form_for_site", lambda *args: None)
    monkeypatch.setattr(environments_awa, "_sparse_form_for_site", lambda *args: None)


def test_fibers_rebuild_w_and_reject_cross_terms() -> None:
    _, tno = _problem(np)
    form = _fiber_form(tno.site_tensors["root"], n_children=len(CHILDREN))
    assert form is not None and isinstance(_sparse_form_for_site(tno, "root"), list)
    rebuilt = np.zeros_like(tno.site_tensors["root"])
    for k, (start, w_k) in enumerate(form):
        index: list[int | slice] = [slice(None), 0, 0, 0]
        index[1 + k] = slice(start, None)
        rebuilt[tuple(index)] += w_k
    np.testing.assert_array_equal(rebuilt, tno.site_tensors["root"])
    assert _sparse_form_for_site(_problem(np, cross_term=True)[1], "root") is None


@pytest.mark.parametrize("backend", BACKENDS)
def test_fiber_contractions_match_dense(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    xp = cupy if backend == "cupy" else np
    tns, tno = _problem(xp)
    rng = np.random.default_rng(4)
    parent_env = xp.ones((1, 1, 1), dtype=xp.complex128)
    child_envs = {c: xp.asarray(_complex(rng, x, r, x)) for c, x, r in zip(CHILDREN, BONDS, RANKS)}
    a = tns.site_tensors["root"]

    def contract():
        matvec = effective_hams._apply_site_effective_ham(tno.topology, tno, "root", parent_env, child_envs, a, sparse_form=environments_awa._sparse_form_for_site(tno, "root"))
        envs = {}
        for target in (_ROOT_DUMMY_PARENT, *CHILDREN):
            env_by_neighbor = environments_awa._env_by_neighbor_for_site(tno.topology, "root", parent_env, child_envs, target_neighbor=target)
            envs[target] = environments_awa._compute_awa_env_toward_neighbor(tns, tno, "root", target, env_by_neighbor)
        return matvec, envs

    fiber_matvec, fiber_envs = contract()
    _use_dense(monkeypatch)
    dense_matvec, dense_envs = contract()
    np.testing.assert_allclose(to_numpy(fiber_matvec), to_numpy(dense_matvec), rtol=1e-12, atol=1e-12)
    for target, env in dense_envs.items():
        np.testing.assert_allclose(to_numpy(fiber_envs[target]), to_numpy(env), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_sweep_with_fiber_root_matches_dense(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    tns, tno = _problem(cupy if backend == "cupy" else np)
    fiber_tns, _ = sweep(TreeTNS(topology=tns.topology, site_tensors=dict(tns.site_tensors)), tno, 0.05)
    _use_dense(monkeypatch)
    dense_tns, _ = sweep(TreeTNS(topology=tns.topology, site_tensors=dict(tns.site_tensors)), tno, 0.05)
    for site in tns.topology.sites:
        np.testing.assert_allclose(to_numpy(fiber_tns.site_tensors[site]), to_numpy(dense_tns.site_tensors[site]), rtol=1e-10, atol=1e-12)
