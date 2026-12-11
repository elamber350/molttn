from __future__ import annotations

import numpy as np
import pytest

from tests._dense_tree_helpers import dense_state_from_tns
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


def _dense_expectation(state: np.ndarray, matrix: np.ndarray, axis: int) -> complex:
    operator = np.array([[1.0]], dtype=np.complex128)
    for axis_idx, dim in enumerate(state.shape):
        operator = np.kron(operator, matrix if axis_idx == axis else np.eye(dim, dtype=np.complex128))
    flat = state.reshape(-1)
    return complex(np.vdot(flat, operator @ flat))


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


def _has_cupy() -> bool:
    try:
        import cupy

        return int(cupy.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def test_compute_site_op_expect_vals_matches_dense_including_projection() -> None:
    tns = _build_three_site_state()
    tns.site_tensors["root"] *= 2.5  # Non-unit norm checks unnormalized raw expectation values.
    state = dense_state_from_tns(tns).reshape(2, 2, 2)
    projected = state.copy()
    projected[1] = 0.0

    x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    non_herm = np.array([[1.0, 2.0 - 1.0j], [3.0 + 0.5j, 4.0]], dtype=np.complex128)
    proj = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    specs = [
        SiteOp("root_id", "root", np.eye(2, dtype=np.complex128)),
        SiteOp("root_x", "root", x),
        SiteOp("right_op", "right", non_herm),
        SiteOp("right_joint", "right", proj, project_onto=("root", 0)),
        SiteOp("right_cond", "right", proj, normalize_expect_vals=True, project_onto=("root", 0)),
    ]
    measured = compute_site_op_expect_vals(tns, specs)

    assert list(measured) == [s.label for s in specs]
    np.testing.assert_allclose(measured["root_id"], _dense_expectation(state, np.eye(2), 0))
    np.testing.assert_allclose(measured["root_x"], _dense_expectation(state, x, 0))
    np.testing.assert_allclose(measured["right_op"], _dense_expectation(state, non_herm, 2))
    np.testing.assert_allclose(measured["right_joint"], _dense_expectation(projected, proj, 2))
    np.testing.assert_allclose(measured["right_cond"], measured["right_joint"] / np.vdot(projected, projected))


def test_validate_site_ops_rejects_invalid_specs() -> None:
    tns = _build_three_site_state()
    with pytest.raises(ValueError, match="invalid project_onto"):
        _validate_site_ops(tns, [SiteOp("bad", "left", np.eye(2), project_onto=("root", 2))])
    with pytest.raises(ValueError, match="not in the tree topology"):
        _resolve_site_ops([SiteOp("missing", "ghost", np.eye(2))], "numpy", tns.phys_dim_by_site)
    with pytest.raises(ValueError, match="bad_dim"):
        _validate_site_ops(tns, [SiteOp("bad_dim", "left", np.eye(3))])
    with pytest.raises(ValueError, match="Duplicate SiteOp label"):
        _validate_site_ops(tns, [SiteOp("dup", "left", np.eye(2)), SiteOp("dup", "right", np.eye(2))])


def test_evolve_records_site_measurements_and_step_seconds() -> None:
    tns, tno = _build_small_problem()
    spec = SiteOp(label="leaf_z", site="leaf", matrix=np.diag([1.0, -1.0]).astype(np.complex128))
    embedded = embed_chi(tns, requested_chi_by_bond={bond: 4 for bond in tns.topology.bonds()})
    expected_initial = compute_site_op_expect_vals(embedded, [spec])["leaf_z"]

    result = evolve(embedded, tno, evolve_times=[0.0, 0.02, 0.04, 0.06], site_ops=[spec], backend="numpy", show_progress=False)

    vals = result.measurements_by_label["leaf_z"]
    assert vals.shape == (4,) and vals.dtype == np.complex128
    np.testing.assert_allclose(vals[0], expected_initial)
    np.testing.assert_allclose(vals[-1], compute_site_op_expect_vals(result.latest_tns, [spec])["leaf_z"])
    step_seconds = result.measurements_by_label["step_seconds"]
    assert np.isnan(step_seconds[0]) and np.all(step_seconds[1:] > 0)
    assert not any(label.startswith("gpu_") for label in result.measurements_by_label)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cupy(), reason="CuPy unavailable")
def test_evolve_records_gpu_memory_series_on_cupy() -> None:
    tns, tno = _build_small_problem()
    spec = SiteOp(label="leaf_z", site="leaf", matrix=np.diag([1.0, -1.0]).astype(np.complex128))
    result = evolve(tns, tno, evolve_times=[0.0, 0.02, 0.04, 0.06], site_ops=[spec], backend="cupy", show_progress=False, gpu_peak_every=2)
    peak, used, pool = (result.measurements_by_label[label] for label in ("gpu_peak_gib", "gpu_used_gib", "gpu_pool_gib"))
    assert np.all(np.isnan(peak[[0, 1, 3]])) and peak[2] > 0
    assert np.all(used > 0) and np.all(pool >= used) and pool[2] >= peak[2]


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cupy(), reason="CuPy unavailable")
def test_gpu_memory_recorder_peak_follows_pool_allocations() -> None:
    import cupy

    from treetn.backend.memory import _GPUMemoryRecorder

    recorder, pool = _GPUMemoryRecorder(), cupy.get_default_memory_pool()
    with recorder.track_peak():
        start = pool.used_bytes()
        big = cupy.empty(2**22, dtype=cupy.complex128)
        del big
        small = cupy.empty(2**10, dtype=cupy.complex128)
    assert recorder._live == pool.used_bytes()
    assert recorder.peak_gib() * 2**30 >= start + 2**26
    del small
