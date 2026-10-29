from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests._dense_reference import hermitian_exponential
from treetn.algorithms._propagation import _apply_exp_operator

_CUPY_SKIP_REASON: str | None = None
try:
    import cupy

    if int(cupy.cuda.runtime.getDeviceCount()) < 1:
        _CUPY_SKIP_REASON = "No CUDA device is available."
except Exception as exc:
    _CUPY_SKIP_REASON = f"CuPy/CUDA unavailable: {exc}"

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(_CUPY_SKIP_REASON is not None, reason=_CUPY_SKIP_REASON or "CuPy unavailable"),
]

from treetn import SiteOp, TreeTNO, TreeTNS, TreeTopology, evolve, load_evolution_run, save_evolution_run
from treetn.algorithms._propagation import _cupy_taylor_norms_kernel
from treetn.backend import is_cupy_array, to_numpy


@pytest.mark.parametrize("term_scale,result_scale", [(0.0, 0.0), (1j, 0.0), (0.1j, 1.0), (1e-20j, 1.0)])
def test_cupy_taylor_norms_match_cupy(term_scale, result_scale) -> None:
    vals = np.arange(24).reshape(4, 6) + 1j * np.arange(24, 48).reshape(4, 6)
    term = cupy.asarray(term_scale * vals)[:, ::-2]
    result = cupy.asarray(result_scale * vals)[:, ::-2]
    norms = complex(_cupy_taylor_norms_kernel()(term, result).item())
    np.testing.assert_allclose([norms.real, norms.imag], [float(cupy.linalg.norm(term)), float(cupy.linalg.norm(result))], rtol=1e-14)


def _one_site_problem() -> tuple[TreeTNS, TreeTNO, tuple[SiteOp, ...]]:
    topology = TreeTopology.from_bonds(sites=("root",), bonds=(), root="root")
    state = np.array([1.0, 0.25j], dtype=np.complex128)
    state /= np.linalg.norm(state)
    ham = np.array([[0.2, 0.1], [0.1, -0.3]], dtype=np.complex128)
    tns = TreeTNS(topology=topology, site_tensors={"root": state.reshape(1, 2)})
    tno = TreeTNO(topology=topology, site_tensors={"root": ham.reshape(1, 2, 2)})
    operators = (
        SiteOp("identity", "root", np.eye(2, dtype=np.complex128)),
        SiteOp("local_hamiltonian", "root", ham),
    )
    return tns, tno, operators


def test_cupy_evolution_matches_numpy_and_hdf5_round_trip(tmp_path: Path) -> None:
    numpy_tns, numpy_tno, numpy_operators = _one_site_problem()
    cupy_tns, cupy_tno, cupy_operators = _one_site_problem()

    numpy_result = evolve(
        numpy_tns,
        numpy_tno,
        evolve_times=[0.0, 0.05, 0.1],
        site_ops=numpy_operators,
        backend="numpy",
    )
    cupy_result = evolve(
        cupy_tns,
        cupy_tno,
        evolve_times=[0.0, 0.05, 0.1],
        site_ops=cupy_operators,
        backend="cupy",
    )

    assert is_cupy_array(cupy_result.latest_tns.site_tensors["root"])
    assert all(isinstance(vals, np.ndarray) for vals in cupy_result.measurements_by_label.values())
    np.testing.assert_allclose(
        to_numpy(cupy_result.latest_tns.site_tensors["root"]),
        numpy_result.latest_tns.site_tensors["root"],
        atol=1e-10,
        rtol=1e-10,
    )
    np.testing.assert_allclose(cupy_result.measurements_by_label["energy"], numpy_result.measurements_by_label["energy"])

    run_path = tmp_path / "cupy_run.h5"
    save_evolution_run(cupy_result, run_path)
    loaded = load_evolution_run(run_path)
    assert isinstance(loaded.latest_tns.site_tensors["root"], np.ndarray)
    np.testing.assert_allclose(
        loaded.latest_tns.site_tensors["root"],
        to_numpy(cupy_result.latest_tns.site_tensors["root"]),
    )
    assert isinstance(loaded.tno.site_tensors["root"], np.ndarray)


@pytest.mark.parametrize("dtype", [np.complex128, np.complex64, np.float64])
def test_cupy_taylor_propagation_matches_dense_expm(dtype) -> None:
    h = np.array([[0.2, 0.1], [0.1, -0.3]], dtype=dtype)
    state = np.array([1.0, 0.25], dtype=dtype)
    time = -0.3j if np.issubdtype(dtype, np.complexfloating) else 0.3
    cupy_h = cupy.asarray(h)
    actual = _apply_exp_operator(lambda psi: cupy_h @ psi, cupy.asarray(state), time, tol=1e-14)
    np.testing.assert_allclose(to_numpy(actual), hermitian_exponential(h, time) @ state, atol=1e-6 if dtype == np.complex64 else 1e-12, rtol=0)
    with pytest.raises(RuntimeError, match="didn't converge"):
        _apply_exp_operator(lambda psi: psi, cupy.asarray(state), 1.0, max_terms=1)
    if dtype == np.complex128:
        big = cupy.asarray(100 * h)
        actual = _apply_exp_operator(lambda psi: big @ psi, cupy.asarray(state), 2j)
        np.testing.assert_allclose(to_numpy(actual), hermitian_exponential(h, 2j * 100) @ state, atol=1e-11, rtol=0)
