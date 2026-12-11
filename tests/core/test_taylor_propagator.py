from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from tests._dense_reference import hermitian_exponential
from treetn.algorithms._propagation import _apply_exp_operator


def _hermitian_problem(seed: int = 1, n: int = 8) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    psi0 = rng.normal(size=n) + 1j * rng.normal(size=n)
    return h + h.conj().T, psi0 / np.linalg.norm(psi0)


def _counted(h: np.ndarray) -> tuple[Callable[[np.ndarray], np.ndarray], list[int]]:
    calls: list[int] = []

    def operator(psi: np.ndarray) -> np.ndarray:
        calls.append(1)
        return h @ psi

    return operator, calls


def test_apply_exp_operator_error_guards() -> None:
    with pytest.raises(RuntimeError, match="didn't converge"):
        _apply_exp_operator(lambda psi: psi, np.array([1.0]), 1.0, tol=1e-14, max_terms=1)
    with pytest.raises(RuntimeError, match="non-finite"):
        _apply_exp_operator(lambda psi: psi, np.array([np.nan + 0j]), -0.1j)


def test_apply_exp_operator_matches_dense_expm_and_splits_large_norm_steps() -> None:
    h, psi0 = _hermitian_problem(seed=0, n=6)
    h = 10 * h
    t = -1j * 2.0
    psi_exact = hermitian_exponential(h, t) @ psi0

    np.testing.assert_allclose(_apply_exp_operator(lambda psi: h @ psi, psi0, -0.02j, tol=1e-14), hermitian_exponential(h, -0.02j) @ psi0, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(_apply_exp_operator(lambda psi: h @ psi, psi0, t), psi_exact, atol=1e-10, rtol=0)
    # Unsplit Taylor terms peak near 1e55 and lose accuracy; cached high term count must still split.
    assert not np.allclose(_apply_exp_operator(lambda psi: h @ psi, psi0, t, max_term_norm_ratio=np.inf), psi_exact, atol=1e-2, rtol=0)
    np.testing.assert_allclose(_apply_exp_operator(lambda psi: h @ psi, psi0, t, term_counts={"site": 300}, key="site"), psi_exact, atol=1e-10, rtol=0)


def test_term_counts_reuse_and_correct_off_estimates() -> None:
    h, psi0 = _hermitian_problem()
    operator, calls = _counted(h)
    reference = _apply_exp_operator(operator, psi0, -0.2j)
    needed = len(calls)

    term_counts: dict[str, int] = {}
    first = _apply_exp_operator(lambda psi: h @ psi, psi0, -0.2j, term_counts=term_counts, key="site")
    assert term_counts == {"site": needed}
    calls.clear()
    second = _apply_exp_operator(operator, psi0, -0.2j, term_counts=term_counts, key="site")
    assert len(calls) == needed
    np.testing.assert_array_equal(first, reference)
    np.testing.assert_array_equal(second, reference)

    for offset in (-5, 4):
        counts = {"site": needed + offset}
        result = _apply_exp_operator(lambda psi: h @ psi, psi0, -0.2j, term_counts=counts, key="site")
        np.testing.assert_allclose(result, reference, atol=1e-13, rtol=0)
        assert counts["site"] == needed


@pytest.mark.gpu
def test_term_counts_match_uncached_on_cupy() -> None:
    cupy = pytest.importorskip("cupy")
    if cupy.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("No CUDA device")
    h, psi0 = (cupy.asarray(array) for array in _hermitian_problem())
    reference = cupy.asnumpy(_apply_exp_operator(lambda psi: h @ psi, psi0, -0.2j))
    term_counts: dict[str, int] = {}
    for _ in range(2):
        result = cupy.asnumpy(_apply_exp_operator(lambda psi: h @ psi, psi0, -0.2j, term_counts=term_counts, key="site"))
        np.testing.assert_allclose(result, reference, atol=1e-14, rtol=0)
    assert term_counts["site"] > 1
