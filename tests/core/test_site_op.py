from __future__ import annotations

import numpy as np
import pytest

from treetn import SiteOp, TreeTNO, TreeTNS, TreeTopology, compute_site_op_expect_vals, embed_chi, evolve
from treetn.networks._validation import _validate_site_ops
from treetn.networks.measurements import _resolve_site_ops


def _build_three_site_state() -> TreeTNS:
    topology = TreeTopology.from_bonds(
        sites=("root", "left", "right"),
        bonds=(("root", "left"), ("root", "right")),
        root="root",
        child_order_by_site={"root": ("left", "right")},
    )
    rng = np.random.default_rng(11)
    return TreeTNS(
        topology=topology,
        site_tensors={
            "root": rng.normal(size=(1, 2, 3, 2)) + 1j * rng.normal(size=(1, 2, 3, 2)),
            "left": rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)),
            "right": rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2)),
        },
    )


def _dense_three_site_state(tns: TreeTNS) -> np.ndarray:
    state = np.einsum(
        "abcs,bt,cu->astu",
        tns.site_tensors["root"],
        tns.site_tensors["left"],
        tns.site_tensors["right"],
    )
    return np.squeeze(state, axis=0)


def _dense_expectation(state: np.ndarray, matrix: np.ndarray, axis: int) -> complex:
    operator: np.ndarray | None = None
    for axis_idx, dim in enumerate(state.shape):
        factor = matrix if axis_idx == axis else np.eye(dim, dtype=np.complex128)
        operator = factor if operator is None else np.kron(operator, factor)
    assert operator is not None
    flat = state.reshape(-1)
    return complex(np.vdot(flat, operator @ flat))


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


def _uniform_requested_chi(tns: TreeTNS, dim: int) -> dict[tuple[str, str], int]:
    return {bond: int(dim) for bond in tns.topology.bonds()}


def test_compute_site_op_expect_vals_matches_dense_expectation_for_one_root_spec() -> None:
    tns = _build_three_site_state()
    state = _dense_three_site_state(tns)
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    spec = SiteOp(label="root_x", site="root", matrix=matrix)

    measured = compute_site_op_expect_vals(tns, [spec])[spec.label]
    expected = _dense_expectation(state, matrix, axis=0)

    assert np.allclose(measured, expected)


def test_compute_site_op_expect_vals_matches_dense_expectation_for_one_leaf_spec() -> None:
    tns = _build_three_site_state()
    state = _dense_three_site_state(tns)
    matrix = np.array(
        [[1.0, 2.0 - 1.0j], [3.0 + 0.5j, 4.0]],
        dtype=np.complex128,
    )
    spec = SiteOp(label="right_op", site="right", matrix=matrix)

    measured = compute_site_op_expect_vals(tns, [spec])[spec.label]
    expected = _dense_expectation(state, matrix, axis=2)

    assert np.allclose(measured, expected)


def test_compute_site_op_expect_vals_matches_dense_expectation_for_multiple_specs_on_one_site() -> None:
    tns = _build_three_site_state()
    tns.site_tensors["root"] *= 2.5
    state = _dense_three_site_state(tns)
    matrices = (
        np.eye(2, dtype=np.complex128),
        np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        np.array(
            [[1.0, 2.0 - 1.0j], [3.0 + 0.5j, 4.0]],
            dtype=np.complex128,
        ),
    )
    specs = [
        SiteOp(label=f"root_op_{idx}", site="root", matrix=matrix)
        for idx, matrix in enumerate(matrices)
    ]

    measured = compute_site_op_expect_vals(tns, specs)

    for spec, matrix in zip(specs, matrices):
        expected = _dense_expectation(state, matrix, axis=0)
        assert np.allclose(measured[spec.label], expected)


def test_compute_site_op_expect_vals_reports_raw_val_for_non_unit_state() -> None:
    tns = _build_three_site_state()
    tns.site_tensors["root"] *= 2.5
    state = _dense_three_site_state(tns)
    matrix = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    spec = SiteOp(label="proj", site="right", matrix=matrix)

    measured = compute_site_op_expect_vals(tns, [spec])[spec.label]
    expected = _dense_expectation(state, matrix, axis=2)

    assert np.allclose(measured, expected)


def test_compute_site_op_expect_vals_projects_onto_selected_basis_state() -> None:
    tns = _build_three_site_state()
    state = _dense_three_site_state(tns)
    projected = state.copy()
    projected[1] = 0.0
    matrix = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    specs = [
        SiteOp(label="plain", site="right", matrix=matrix),
        SiteOp(label="joint", site="right", matrix=matrix, project_onto=("root", 0)),
        SiteOp(label="conditional", site="right", matrix=matrix, normalize_expect_vals=True, project_onto=("root", 0)),
    ]

    measured = compute_site_op_expect_vals(tns, specs)

    assert list(measured) == ["plain", "joint", "conditional"]
    assert np.allclose(measured["plain"], _dense_expectation(state, matrix, axis=2))
    assert np.allclose(measured["joint"], _dense_expectation(projected, matrix, axis=2))
    assert np.allclose(measured["conditional"], measured["joint"] / np.vdot(projected, projected))


def test_validate_site_ops_rejects_invalid_project_onto() -> None:
    tns = _build_three_site_state()
    spec = SiteOp(label="bad_project_onto", site="left", matrix=np.eye(2, dtype=np.complex128), project_onto=("root", 2))

    with pytest.raises(ValueError, match="invalid project_onto"):
        _validate_site_ops(tns, [spec])


def test_validate_site_ops_rejects_unknown_site() -> None:
    tns = _build_three_site_state()
    spec = SiteOp(label="missing", site="ghost", matrix=np.eye(2, dtype=np.complex128))

    with pytest.raises(ValueError, match="not in the tree topology"):
        _resolve_site_ops([spec], "numpy", tns.phys_dim_by_site)


def test_validate_site_ops_rejects_dimension_mismatch() -> None:
    tns = _build_three_site_state()
    spec = SiteOp(
        label="bad_dim",
        site="left",
        matrix=np.eye(3, dtype=np.complex128),
    )

    with pytest.raises(ValueError) as caught:
        _validate_site_ops(tns, [spec])
    message = str(caught.value)
    assert all(detail in message for detail in ("bad_dim", "left", "(2, 2)", "(3, 3)"))


def test_validate_site_ops_rejects_duplicate_labels() -> None:
    tns = _build_three_site_state()
    specs = [
        SiteOp(label="dup", site="left", matrix=np.eye(2, dtype=np.complex128)),
        SiteOp(label="dup", site="right", matrix=np.eye(2, dtype=np.complex128)),
    ]

    with pytest.raises(ValueError, match="Duplicate SiteOp label"):
        _validate_site_ops(tns, specs)


def test_evolve_records_site_measurements_without_hist() -> None:
    tns, tno = _build_small_problem()
    z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    spec = SiteOp(label="leaf_z", site="leaf", matrix=z)
    tns = embed_chi(tns, requested_chi_by_bond=_uniform_requested_chi(tns, 4))

    result = evolve(
        tns,
        tno,
        evolve_times=[0.0, 0.02, 0.04, 0.06],
        site_ops=[spec],
    )

    assert not hasattr(result, "hist")
    assert np.allclose(result.times, np.array([0.0, 0.02, 0.04, 0.06], dtype=np.float64))
    assert result.measurements_by_label["leaf_z"].shape == (4,)
    assert result.measurements_by_label["leaf_z"].dtype == np.complex128


def test_evolve_measurements_include_initial_and_final_samples() -> None:
    tns, tno = _build_small_problem()
    z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    spec = SiteOp(label="leaf_z", site="leaf", matrix=z)
    requested_chi_by_bond = _uniform_requested_chi(tns, 4)
    embedded_initial = embed_chi(tns, requested_chi_by_bond=requested_chi_by_bond)
    expected_initial = compute_site_op_expect_vals(embedded_initial, [spec])[spec.label]

    result = evolve(
        embedded_initial,
        tno,
        evolve_times=[0.0, 0.02, 0.04, 0.06],
        site_ops=[spec],
    )

    measurements = result.measurements_by_label["leaf_z"]
    assert measurements.shape == (4,)
    assert np.allclose(measurements[0], expected_initial)
    assert np.allclose(measurements[-1], compute_site_op_expect_vals(result.latest_tns, [spec])[spec.label])
