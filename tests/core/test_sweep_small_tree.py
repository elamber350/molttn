from __future__ import annotations

import numpy as np
import pytest

from tests._dense_tree_helpers import align_global_phase, dense_matrix_from_tno, dense_state_from_tns, exact_evolution
from treetn import SiteOp, TreeTNO, TreeTNS, TreeTopology, evolve
from treetn.algorithms.tree1tdvp import sweep
from treetn.dynamics.schmidt import _parent_bond_schmidt_coeffs
from treetn.networks import embed_chi, validate_tns_tno_compatibility
from treetn.networks.environments import _compute_awa_child_envs


def _build_small_problem() -> tuple[TreeTNS, TreeTNO]:
    topology = TreeTopology.from_bonds(sites=("root", "leaf"), bonds=(("root", "leaf"),), root="root")
    rng = np.random.default_rng(7)
    tns = TreeTNS(
        topology=topology,
        site_tensors={
            "root": rng.normal(size=(1, 2, 2)) + 1j * rng.normal(size=(1, 2, 2)),
            "leaf": rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)),
        },
    )
    z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    tno = TreeTNO(topology=topology, site_tensors={"root": z.reshape(1, 1, 2, 2), "leaf": x.reshape(1, 2, 2)})
    return tns, tno


def _build_product_two_site_problem() -> tuple[TreeTNS, TreeTNO]:
    topology = TreeTopology.from_bonds(sites=("root", "leaf"), bonds=(("root", "leaf"),), root="root")
    tns = TreeTNS.from_product_state(
        topology,
        {
            "root": np.array([1.0, 1.0j], dtype=np.complex128) / np.sqrt(2.0),
            "leaf": np.array([1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0),
        },
    )
    z, x, ident = np.diag([1.0, -1.0]).astype(np.complex128), np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128), np.eye(2, dtype=np.complex128)
    root = np.stack([0.25 * z, ident])[None]
    leaf = np.stack([ident, 0.35 * x])
    return tns, TreeTNO(topology=topology, site_tensors={"root": root, "leaf": leaf})


def _build_product_branching_problem() -> tuple[TreeTNS, TreeTNO]:
    topology = TreeTopology.from_bonds(
        sites=("root", "left", "right"),
        bonds=(("root", "left"), ("root", "right")),
        root="root",
        child_order_by_site={"root": ("left", "right")},
    )
    tns = TreeTNS.from_product_state(
        topology,
        {
            "root": np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0),
            "left": np.array([1.0, 1.0j], dtype=np.complex128) / np.sqrt(2.0),
            "right": np.array([1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0),
        },
    )
    z, x, ident = np.diag([1.0, -1.0]).astype(np.complex128), np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128), np.eye(2, dtype=np.complex128)
    root = np.zeros((1, 2, 2, 2, 2), dtype=np.complex128)
    root[0, 0, 0], root[0, 1, 0], root[0, 0, 1] = 0.2 * z, ident, ident
    left = np.stack([ident, 0.3 * x])
    right = np.stack([ident, -0.15 * z])
    return tns, TreeTNO(topology=topology, site_tensors={"root": root, "left": left, "right": right})


def _build_dormant_tail_problem() -> tuple[TreeTNS, TreeTNO]:
    """Chain root - mid - tail - tail_end whose tail sites have physical dimension one but nonzero Hamiltonian terms."""
    topology = TreeTopology.from_bonds(sites=("root", "mid", "tail", "tail_end"), bonds=(("root", "mid"), ("mid", "tail"), ("tail", "tail_end")), root="root")
    tns = TreeTNS.from_product_state(
        topology,
        {
            "root": np.array([1.0, 1.0j], dtype=np.complex128) / np.sqrt(2.0),
            "mid": np.array([0.8, 0.6], dtype=np.complex128),
            "tail": np.ones(1, dtype=np.complex128),
            "tail_end": np.ones(1, dtype=np.complex128),
        },
    )
    z, x, ident = np.diag([1.0, -1.0]).astype(np.complex128), np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128), np.eye(2, dtype=np.complex128)
    root = np.stack([0.25 * z, ident, 0.3 * x])[None]
    mid = np.zeros((3, 2, 2, 2), dtype=np.complex128)
    mid[0, 0], mid[1, 0], mid[1, 1], mid[2, 0] = ident, 0.1 * z, ident, x
    tail = np.zeros((2, 2, 1, 1), dtype=np.complex128)
    tail[0, 0], tail[1, 0], tail[1, 1] = 1.0, 0.2, 1.0
    tail_end = np.array([[[1.0]], [[-0.15]]], dtype=np.complex128)
    return tns, TreeTNO(topology=topology, site_tensors={"root": root, "mid": mid, "tail": tail, "tail_end": tail_end})


def _uniform_requested_chi(tns: TreeTNS, dim: int) -> dict[tuple[str, str], int]:
    return dict.fromkeys(tns.topology.bonds(), int(dim))


def _root_identity_site_op(tns: TreeTNS) -> tuple[SiteOp, ...]:
    root = tns.topology.root
    return (SiteOp("root_identity", root, np.eye(tns.phys_dim_by_site[root], dtype=np.complex128)),)


def test_single_sweep_preserves_shapes_and_root_awa_environment() -> None:
    tns, tno = _build_product_branching_problem()
    awa = _compute_awa_child_envs(tns, tno)
    psi = dense_state_from_tns(tns)
    np.testing.assert_allclose(complex(awa["root"].item()), np.vdot(psi, dense_matrix_from_tno(tno) @ psi), atol=1e-12, rtol=0.0)

    original_root = tns.site_tensors["root"].copy()
    tns_next, awa_next = sweep(tns, tno, dt=0.05, awa_child_env_by_site=awa)
    assert tns_next is tns and awa_next is awa
    validate_tns_tno_compatibility(tns_next, tno)
    np.testing.assert_allclose(awa_next["root"], _compute_awa_child_envs(tns_next, tno)["root"])
    assert not np.allclose(tns_next.site_tensors["root"], original_root)


def test_sweep_reports_each_bond_with_exact_schmidt_coeffs() -> None:
    tns, tno = _build_product_branching_problem()
    tns = embed_chi(tns, requested_chi_by_bond=_uniform_requested_chi(tns, 2))
    reported_sites = []

    def check_bond(site, tensor):
        reported_sites.append(site)
        axis = {"left": 1, "right": 2}[site]
        matrix = np.moveaxis(dense_state_from_tns(tns).reshape(2, 2, 2), axis, 0).reshape(2, -1)
        expected = np.linalg.svd(matrix, compute_uv=False)
        actual = _parent_bond_schmidt_coeffs(tensor)
        np.testing.assert_allclose(actual / np.linalg.norm(actual), expected / np.linalg.norm(expected), atol=1e-12)

    sweep(tns, tno, dt=0.05, on_bond_return=check_bond)
    assert reported_sites == ["left", "right"]


def test_sweep_skips_one_dimensional_subtrees_and_matches_exact_evolution() -> None:
    tns, tno = _build_dormant_tail_problem()
    tns = embed_chi(tns, requested_chi_by_bond=_uniform_requested_chi(tns, 2))
    tns.canonicalize()
    awa = _compute_awa_child_envs(tns, tno)
    frozen_tensors = {site: tns.site_tensors[site] for site in ("tail", "tail_end")}
    frozen_envs = {site: awa[site] for site in ("tail", "tail_end")}
    psi0 = dense_state_from_tns(tns)
    reported_sites = []

    for _ in range(3):
        sweep(tns, tno, dt=0.01, awa_child_env_by_site=awa, on_bond_return=lambda site, tensor: reported_sites.append(site))

    for site in frozen_tensors:
        assert tns.site_tensors[site] is frozen_tensors[site]
        assert awa[site] is frozen_envs[site]
    assert sorted(reported_sites) == sorted(["mid", "tail", "tail_end"] * 3)
    # No global-phase alignment: the tail's constant energy must still enter the phase.
    psi_exact = exact_evolution(dense_matrix_from_tno(tno), psi0, np.asarray([0.03], dtype=np.float64))[0]
    np.testing.assert_allclose(dense_state_from_tns(tns), psi_exact, atol=1e-6)


@pytest.mark.parametrize("normalize_after_step", [False, True])
def test_imaginary_evolution_tracks_norm_and_root_energy(normalize_after_step: bool) -> None:
    tns, tno = _build_small_problem()
    expected_norms = [np.linalg.norm(dense_state_from_tns(tns))]
    result = evolve(
        tns,
        tno,
        evolve_times=[0.0, 0.01, 0.02],
        site_ops=(),
        imaginary_time=True,
        normalize_after_step=normalize_after_step,
        after_step_hook=lambda run: expected_norms.append(np.linalg.norm(dense_state_from_tns(run.latest_tns))),
        backend="numpy",
        show_progress=False,
    )
    np.testing.assert_allclose(result.measurements_by_label["norm"], expected_norms, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result.measurements_by_label["energy"][-1], _compute_awa_child_envs(result.latest_tns, tno)["root"].item())
    if normalize_after_step:
        np.testing.assert_allclose(result.measurements_by_label["norm"][1:], 1.0, atol=1e-12)


def test_evolve_schmidt_sampling_and_grid_validation() -> None:
    tns, tno = _build_product_branching_problem()
    embedded = embed_chi(tns, requested_chi_by_bond=_uniform_requested_chi(tns, 2))
    result = evolve(embedded, tno, evolve_times=[0.0, 0.02, 0.04, 0.06], site_ops=_root_identity_site_op(embedded), schmidt_times=[0.06, 0.02, 0.02])

    assert result.schmidt_hist is not None
    times, schmidt_coeffs = result.schmidt_hist
    np.testing.assert_allclose(times, [0.02, 0.06])
    assert set(schmidt_coeffs) == {"left", "right"}
    assert all(arr.shape[0] == 2 and arr.shape[1] >= 1 for arr in schmidt_coeffs.values())

    for bad_times in ([], [0.0, 0.02, 0.02], [0.0, 0.02, 0.01]):
        with pytest.raises(ValueError, match="evolve_times"):
            evolve(tns, tno, evolve_times=bad_times, site_ops=())
    with pytest.raises(ValueError, match="post-step times from evolve_times"):
        evolve(tns, tno, evolve_times=[0.0, 0.02, 0.04], site_ops=(), schmidt_times=[0.03])


def test_single_bond_tree_matches_exact_short_time() -> None:
    tns, tno = _build_product_two_site_problem()
    embedded = embed_chi(tns, requested_chi_by_bond=_uniform_requested_chi(tns, 2))
    psi_exact = exact_evolution(dense_matrix_from_tno(tno), dense_state_from_tns(embedded), np.asarray([0.05]))[0]
    result = evolve(embedded, tno, evolve_times=[0.0, 0.01, 0.03, 0.05], site_ops=_root_identity_site_op(embedded))
    assert np.linalg.norm(align_global_phase(psi_exact, dense_state_from_tns(result.latest_tns)) - psi_exact) < 1e-6


def test_branching_tree_matches_exact_short_time() -> None:
    tns, tno = _build_product_branching_problem()
    embedded = embed_chi(tns, requested_chi_by_bond=_uniform_requested_chi(tns, 2))
    psi_exact = exact_evolution(dense_matrix_from_tno(tno), dense_state_from_tns(embedded), np.asarray([0.03]))[0]
    result = evolve(embedded, tno, evolve_times=np.linspace(0.0, 0.03, 4), site_ops=_root_identity_site_op(embedded))
    psi_tree = dense_state_from_tns(result.latest_tns)
    assert abs(np.linalg.norm(psi_tree) - 1.0) < 1e-10
    assert np.linalg.norm(align_global_phase(psi_exact, psi_tree) - psi_exact) < 2e-6


def test_zero_ham_leaves_state_unchanged() -> None:
    tns, tno = _build_product_two_site_problem()
    zero_tno = TreeTNO(topology=tno.topology, site_tensors={"root": np.zeros((1, 1, 2, 2), dtype=np.complex128), "leaf": np.zeros((1, 2, 2), dtype=np.complex128)})
    embedded = embed_chi(tns, requested_chi_by_bond=_uniform_requested_chi(tns, 2))
    psi0 = dense_state_from_tns(embedded)
    result = evolve(embedded, zero_tno, evolve_times=np.linspace(0.0, 0.2, 5), site_ops=())
    assert np.linalg.norm(align_global_phase(psi0, dense_state_from_tns(result.latest_tns)) - psi0) < 1e-12


def test_sweep_term_counts_match_uncached_sweeps() -> None:
    tns, tno = _build_product_branching_problem()
    cached, plain = tns.copy(), tns.copy()
    cached_envs = plain_envs = None
    term_counts: dict = {}

    for _ in range(4):
        cached, cached_envs = sweep(cached, tno, 0.05, awa_child_env_by_site=cached_envs, term_counts=term_counts)
        plain, plain_envs = sweep(plain, tno, 0.05, awa_child_env_by_site=plain_envs)

    assert {key[1] for key in term_counts} == {"site_first", "site_second", "bond_down", "bond_up"}
    for site in tns.topology.sites:
        np.testing.assert_allclose(cached.site_tensors[site], plain.site_tensors[site], atol=1e-13, rtol=0)
