from __future__ import annotations

from importlib import import_module

import numpy as np
import pytest

from tests._dense_tree_helpers import align_global_phase, dense_matrix_from_tno, dense_state_from_tns, exact_evolution
from treetn import SiteOp, TreeTNO, TreeTNS, TreeTopology, evolve
from treetn.algorithms.tree1tdvp import sweep
from treetn.dynamics.schmidt import _parent_bond_schmidt_coeffs
from treetn.networks import embed_chi, validate_tns_tno_compatibility
from treetn.networks.environments import _compute_awa_child_envs


def _build_small_problem() -> tuple[TreeTNS, TreeTNO]:
    topology = TreeTopology.from_bonds(
        sites=("root", "leaf"),
        bonds=(("root", "leaf"),),
        root="root",
    )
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
    tno = TreeTNO(
        topology=topology,
        site_tensors={
            "root": np.reshape(z, (1, 1, 2, 2)),
            "leaf": np.reshape(x, (1, 2, 2)),
        },
    )
    return tns, tno


def _build_product_two_site_problem() -> tuple[TreeTNS, TreeTNO]:
    topology = TreeTopology.from_bonds(
        sites=("root", "leaf"),
        bonds=(("root", "leaf"),),
        root="root",
    )

    root_state = np.array([1.0, 1.0j], dtype=np.complex128) / np.sqrt(2.0)
    leaf_state = np.array([1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0)
    tns = TreeTNS(
        topology=topology,
        site_tensors={
            "root": np.reshape(root_state, (1, 1, 2)),
            "leaf": np.reshape(leaf_state, (1, 2)),
        },
    )

    z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    ident = np.eye(2, dtype=np.complex128)
    root = np.zeros((1, 2, 2, 2), dtype=np.complex128)
    root[0, 0] = 0.25 * z
    root[0, 1] = ident
    leaf = np.zeros((2, 2, 2), dtype=np.complex128)
    leaf[0] = ident
    leaf[1] = 0.35 * x
    tno = TreeTNO(
        topology=topology,
        site_tensors={"root": root, "leaf": leaf},
    )
    return tns, tno


def _build_product_branching_problem() -> tuple[TreeTNS, TreeTNO]:
    topology = TreeTopology.from_bonds(
        sites=("root", "left", "right"),
        bonds=(("root", "left"), ("root", "right")),
        root="root",
        child_order_by_site={"root": ("left", "right")},
    )

    root_state = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    left_state = np.array([1.0, 1.0j], dtype=np.complex128) / np.sqrt(2.0)
    right_state = np.array([1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0)
    tns = TreeTNS(
        topology=topology,
        site_tensors={
            "root": np.zeros((1, 1, 1, 2), dtype=np.complex128),
            "left": np.reshape(left_state, (1, 2)),
            "right": np.reshape(right_state, (1, 2)),
        },
    )
    tns.site_tensors["root"][0, 0, 0, :] = root_state

    z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    ident = np.eye(2, dtype=np.complex128)
    root = np.zeros((1, 2, 2, 2, 2), dtype=np.complex128)
    root[0, 0, 0] = 0.2 * z
    root[0, 1, 0] = ident
    root[0, 0, 1] = ident
    left = np.zeros((2, 2, 2), dtype=np.complex128)
    left[0] = ident
    left[1] = 0.3 * x
    right = np.zeros((2, 2, 2), dtype=np.complex128)
    right[0] = ident
    right[1] = -0.15 * z
    tno = TreeTNO(
        topology=topology,
        site_tensors={"root": root, "left": left, "right": right},
    )
    return tns, tno


def _build_zero_h_problem() -> tuple[TreeTNS, TreeTNO]:
    topology = TreeTopology.from_bonds(
        sites=("root", "leaf"),
        bonds=(("root", "leaf"),),
        root="root",
    )
    root_state = np.array([1.0, 0.5j], dtype=np.complex128)
    root_state /= np.linalg.norm(root_state)
    leaf_state = np.array([1.0, -0.25], dtype=np.complex128)
    leaf_state /= np.linalg.norm(leaf_state)
    tns = TreeTNS(
        topology=topology,
        site_tensors={
            "root": np.reshape(root_state, (1, 1, 2)),
            "leaf": np.reshape(leaf_state, (1, 2)),
        },
    )
    zero_root = np.zeros((1, 1, 2, 2), dtype=np.complex128)
    zero_leaf = np.zeros((1, 2, 2), dtype=np.complex128)
    tno = TreeTNO(
        topology=topology,
        site_tensors={"root": zero_root, "leaf": zero_leaf},
    )
    return tns, tno


def _build_dormant_tail_problem() -> tuple[TreeTNS, TreeTNO]:
    """Chain root - mid - tail - tail_end whose tail sites have physical dimension one but nonzero Hamiltonian terms."""
    topology = TreeTopology.from_bonds(
        sites=("root", "mid", "tail", "tail_end"),
        bonds=(("root", "mid"), ("mid", "tail"), ("tail", "tail_end")),
        root="root",
    )
    tns = TreeTNS(
        topology=topology,
        site_tensors={
            "root": np.reshape(np.array([1.0, 1.0j], dtype=np.complex128) / np.sqrt(2.0), (1, 1, 2)),
            "mid": np.reshape(np.array([0.8, 0.6], dtype=np.complex128), (1, 1, 2)),
            "tail": np.ones((1, 1, 1), dtype=np.complex128),
            "tail_end": np.ones((1, 1), dtype=np.complex128),
        },
    )

    # Operator bond channels: 0 = term placed upstream, 1 = local term pending, 2 = x coupling pending.
    z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    ident = np.eye(2, dtype=np.complex128)
    root = np.zeros((1, 3, 2, 2), dtype=np.complex128)
    root[0, 0], root[0, 1], root[0, 2] = 0.25 * z, ident, 0.3 * x
    mid = np.zeros((3, 2, 2, 2), dtype=np.complex128)
    mid[0, 0], mid[1, 0], mid[1, 1], mid[2, 0] = ident, 0.1 * z, ident, x
    tail = np.zeros((2, 2, 1, 1), dtype=np.complex128)
    tail[0, 0], tail[1, 0], tail[1, 1] = 1.0, 0.2, 1.0
    tail_end = np.zeros((2, 1, 1), dtype=np.complex128)
    tail_end[0], tail_end[1] = 1.0, -0.15
    tno = TreeTNO(topology=topology, site_tensors={"root": root, "mid": mid, "tail": tail, "tail_end": tail_end})
    return tns, tno


def _uniform_requested_chi(tns: TreeTNS, dim: int) -> dict[tuple[str, str], int]:
    return {bond: int(dim) for bond in tns.topology.bonds()}


def _root_identity_site_op(tns: TreeTNS) -> tuple[SiteOp, ...]:
    root = tns.topology.root
    return (SiteOp("root_identity", root, np.eye(tns.phys_dim_by_site[root], dtype=np.complex128)),)


def test_single_sweep_runs_and_preserves_tree_shapes() -> None:
    tns, tno = _build_small_problem()
    awa_child_env_by_site = _compute_awa_child_envs(tns, tno)
    original_root = tns.site_tensors["root"].copy()
    tns_next, awa_child_env_by_site_next = sweep(
        tns, tno, dt=0.05, awa_child_env_by_site=awa_child_env_by_site
    )

    assert tns_next is tns
    assert awa_child_env_by_site_next is awa_child_env_by_site
    validate_tns_tno_compatibility(tns_next, tno)
    assert awa_child_env_by_site_next["root"].shape == (1, 1, 1)
    assert awa_child_env_by_site_next["leaf"].ndim == 3
    fresh_awa_child_env_by_site = _compute_awa_child_envs(tns_next, tno)
    assert np.allclose(awa_child_env_by_site_next["root"], fresh_awa_child_env_by_site["root"])
    assert not np.allclose(tns_next.site_tensors["root"], original_root)


def test_evolve_uses_single_site_tdvp_sweep(monkeypatch) -> None:
    steps = []

    def record_sweep(*args, **kwargs):
        steps.append(args[2])
        return sweep(*args, **kwargs)

    monkeypatch.setattr(import_module("treetn.dynamics.evolve"), "sweep", record_sweep)
    tns, tno = _build_small_problem()
    evolve(tns, tno, evolve_times=[0.0, 0.05], site_ops=(), backend="numpy", show_progress=False)
    assert steps == [0.05]


def test_root_awa_environment_matches_dense_expectation() -> None:
    tns, tno = _build_product_branching_problem()
    awa_child_env_by_site = _compute_awa_child_envs(tns, tno)
    psi = dense_state_from_tns(tns)
    dense_h = dense_matrix_from_tno(tno)

    measured = complex(awa_child_env_by_site[tns.topology.root].item())

    np.testing.assert_allclose(measured, np.vdot(psi, dense_h @ psi), atol=1e-12, rtol=0.0)


def test_sweep_reports_each_bond_while_its_tensor_holds_the_orthogonality_center() -> None:
    tns, tno = _build_product_branching_problem()
    tns = embed_chi(tns, requested_chi_by_bond=_uniform_requested_chi(tns, 2))
    reported_sites = []

    def check_bond(site, tensor):
        reported_sites.append(site)
        axis = {"left": 1, "right": 2}[site]
        dense = dense_state_from_tns(tns).reshape(2, 2, 2)
        matrix = np.moveaxis(dense, axis, 0).reshape(2, -1)
        expected = np.linalg.svd(matrix, compute_uv=False)
        actual = _parent_bond_schmidt_coeffs(tensor)
        np.testing.assert_allclose(actual / np.linalg.norm(actual), expected / np.linalg.norm(expected), atol=1e-12)

    sweep(tns, tno, dt=0.05, on_bond_return=check_bond)
    assert reported_sites == ["left", "right"]


def test_sweep_skips_one_dimensional_subtrees_and_matches_exact_evolution() -> None:
    tns, tno = _build_dormant_tail_problem()
    tns = embed_chi(tns, requested_chi_by_bond=_uniform_requested_chi(tns, 2))
    tns.canonicalize()
    awa_child_env_by_site = _compute_awa_child_envs(tns, tno)
    frozen_tensors = {site: tns.site_tensors[site] for site in ("tail", "tail_end")}
    frozen_envs = {site: awa_child_env_by_site[site] for site in ("tail", "tail_end")}
    psi0 = dense_state_from_tns(tns)
    reported_sites = []

    for _ in range(3):
        sweep(tns, tno, dt=0.01, awa_child_env_by_site=awa_child_env_by_site, on_bond_return=lambda site, tensor: reported_sites.append(site))

    for site in frozen_tensors:
        assert tns.site_tensors[site] is frozen_tensors[site]
        assert awa_child_env_by_site[site] is frozen_envs[site]
    assert sorted(reported_sites) == sorted(["mid", "tail", "tail_end"] * 3)
    # No global-phase alignment: the tail's constant energy must still enter the phase.
    psi_exact = exact_evolution(dense_matrix_from_tno(tno), psi0, np.asarray([0.03], dtype=np.float64))[0]
    np.testing.assert_allclose(dense_state_from_tns(tns), psi_exact, atol=1e-6)


def test_normalized_evolution_keeps_root_environment_current() -> None:
    tns, tno = _build_small_problem()
    result = evolve(
        tns,
        tno,
        evolve_times=[0.0, 0.01],
        site_ops=(),
        imaginary_time=True,
        normalize_after_step=True,
    )

    fresh_awa_child_env_by_site = _compute_awa_child_envs(result.latest_tns, tno)
    assert np.allclose(
        result.measurements_by_label["energy"][-1], fresh_awa_child_env_by_site["root"].item(),
    )


@pytest.mark.parametrize("normalize_after_step", [False, True])
def test_evolve_records_norm_matching_dense_state(normalize_after_step: bool) -> None:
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
    assert result.measurements_by_label["norm"].shape == result.times.shape
    if normalize_after_step:
        np.testing.assert_allclose(result.measurements_by_label["norm"][1:], 1.0, atol=1e-12)


def test_evolve_runs_multiple_steps_without_hist_snapshots() -> None:
    tns, tno = _build_small_problem()
    tns = embed_chi(tns, requested_chi_by_bond=_uniform_requested_chi(tns, 4))
    result = evolve(
        tns,
        tno,
        evolve_times=[0.0, 0.02, 0.04, 0.06],
        site_ops=_root_identity_site_op(tns),
    )
    assert not hasattr(result, "hist")
    np.testing.assert_allclose(result.times, np.array([0.0, 0.02, 0.04, 0.06], dtype=np.float64))
    assert result.measurements_by_label["energy"].shape == result.times.shape
    validate_tns_tno_compatibility(result.latest_tns, tno)


@pytest.mark.parametrize("evolve_times", [[], [0.0, 0.02, 0.02], [0.0, 0.02, 0.01]])
def test_evolve_rejects_invalid_time_grids(evolve_times: list[float]) -> None:
    tns, tno = _build_small_problem()
    with pytest.raises(ValueError, match="evolve_times"):
        evolve(tns, tno, evolve_times=evolve_times, site_ops=())


def test_evolve_records_schmidt_for_each_step_and_non_root_site() -> None:
    tns, tno = _build_product_branching_problem()
    tns = embed_chi(tns, requested_chi_by_bond=_uniform_requested_chi(tns, 2))
    result = evolve(
        tns,
        tno,
        evolve_times=[0.0, 0.05, 0.1],
        site_ops=_root_identity_site_op(tns),
        schmidt_times=[0.05, 0.1],
    )

    assert result.schmidt_hist is not None
    times, schmidt_coeffs = result.schmidt_hist
    np.testing.assert_allclose(times, np.array([0.05, 0.1], dtype=np.float64))
    assert set(schmidt_coeffs) == {"left", "right"}
    assert schmidt_coeffs["left"].shape[0] == 2
    assert schmidt_coeffs["right"].shape[0] == 2
    assert schmidt_coeffs["left"].shape[1] >= 1
    assert schmidt_coeffs["right"].shape[1] >= 1


def test_evolve_records_schmidt_only_at_requested_times() -> None:
    tns, tno = _build_product_branching_problem()
    tns = embed_chi(tns, requested_chi_by_bond=_uniform_requested_chi(tns, 2))
    result = evolve(
        tns,
        tno,
        evolve_times=[0.0, 0.02, 0.04, 0.06],
        site_ops=_root_identity_site_op(tns),
        schmidt_times=[0.06, 0.02, 0.02],
    )

    assert result.schmidt_hist is not None
    times, schmidt_coeffs = result.schmidt_hist
    np.testing.assert_allclose(times, np.array([0.02, 0.06], dtype=np.float64))
    assert set(schmidt_coeffs) == {"left", "right"}
    assert schmidt_coeffs["left"].shape[0] == 2
    assert schmidt_coeffs["right"].shape[0] == 2
    assert schmidt_coeffs["left"].shape[1] >= 1
    assert schmidt_coeffs["right"].shape[1] >= 1


def test_evolve_rejects_schmidt_times_between_steps() -> None:
    tns, tno = _build_product_branching_problem()

    with pytest.raises(ValueError, match="post-step times from evolve_times"):
        evolve(
            tns,
            tno,
            evolve_times=[0.0, 0.02, 0.04, 0.06],
            site_ops=_root_identity_site_op(tns),
            schmidt_times=[0.03],
        )


def test_single_bond_tree_matches_exact_short_time() -> None:
    tns, tno = _build_product_two_site_problem()
    requested_chi_by_bond = _uniform_requested_chi(tns, 2)
    embedded = embed_chi(tns, requested_chi_by_bond=requested_chi_by_bond)
    dense_h = dense_matrix_from_tno(tno)
    psi0 = dense_state_from_tns(embedded)

    result = evolve(
        embedded,
        tno,
        evolve_times=[0.0, 0.01, 0.03, 0.05],
        site_ops=_root_identity_site_op(embedded),
    )
    psi_exact = exact_evolution(dense_h, psi0, np.asarray([0.05], dtype=np.float64))[0]
    psi_tree = dense_state_from_tns(result.latest_tns)
    aligned = align_global_phase(psi_exact, psi_tree)
    assert np.linalg.norm(aligned - psi_exact) < 1e-6


def test_branching_tree_matches_exact_short_time() -> None:
    tns, tno = _build_product_branching_problem()
    requested_chi_by_bond = _uniform_requested_chi(tns, 2)
    embedded = embed_chi(tns, requested_chi_by_bond=requested_chi_by_bond)
    dense_h = dense_matrix_from_tno(tno)
    psi0 = dense_state_from_tns(embedded)

    result = evolve(
        embedded,
        tno,
        evolve_times=np.linspace(0.0, 0.03, 4),
        site_ops=_root_identity_site_op(embedded),
    )
    psi_exact = exact_evolution(dense_h, psi0, np.asarray([0.03], dtype=np.float64))[0]
    psi_tree = dense_state_from_tns(result.latest_tns)
    aligned = align_global_phase(psi_exact, psi_tree)
    assert np.linalg.norm(aligned - psi_exact) < 2e-6


def test_evolve_preserves_norm_on_short_run() -> None:
    tns, tno = _build_product_branching_problem()
    tns = embed_chi(tns, requested_chi_by_bond=_uniform_requested_chi(tns, 2))
    result = evolve(
        tns,
        tno,
        evolve_times=np.linspace(0.0, 0.04, 5),
        site_ops=_root_identity_site_op(tns),
    )
    assert abs(np.linalg.norm(dense_state_from_tns(result.latest_tns)) - 1.0) < 1e-10


def test_zero_ham_leaves_state_unchanged() -> None:
    tns, tno = _build_zero_h_problem()
    requested_chi_by_bond = _uniform_requested_chi(tns, 2)
    embedded = embed_chi(tns, requested_chi_by_bond=requested_chi_by_bond)
    psi0 = dense_state_from_tns(embedded)
    result = evolve(
        embedded,
        tno,
        evolve_times=np.linspace(0.0, 0.2, 5),
        site_ops=_root_identity_site_op(embedded),
    )
    psi_tree = dense_state_from_tns(result.latest_tns)
    aligned = align_global_phase(psi0, psi_tree)
    assert np.linalg.norm(aligned - psi0) < 1e-12
