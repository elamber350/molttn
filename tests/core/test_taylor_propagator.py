from __future__ import annotations

import numpy as np
import pytest

from tests._dense_reference import hermitian_exponential
from treetn.algorithms._propagation import _apply_exp_operator


def test_apply_exp_operator_raises_when_safety_limit_is_reached() -> None:
    with pytest.raises(RuntimeError, match="didn't converge"):
        _apply_exp_operator(lambda psi: psi, np.array([1.0]), 1.0, tol=1e-14, max_terms=1)


def test_apply_exp_operator_raises_instead_of_hanging_on_nan() -> None:
    with pytest.raises(RuntimeError, match="non-finite"):
        _apply_exp_operator(lambda psi: psi, np.array([np.nan + 0j]), -0.1j)


def test_apply_exp_operator_matches_dense_expm_for_small_system() -> None:
    h = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    psi0 = np.array([1.0, 0.0], dtype=np.complex128)
    t = -1j * 0.3

    psi_taylor = _apply_exp_operator(lambda psi: h @ psi, psi0, t, tol=1e-14)
    psi_dense = hermitian_exponential(h, t) @ psi0

    assert np.allclose(psi_taylor, psi_dense, atol=1e-12, rtol=1e-12)


def test_apply_exp_operator_splits_large_norm_steps_to_stay_accurate() -> None:
    # |eigenvalue * time| up to ~130: unsplit, the Taylor terms peak near 1e55 and the sum is rounding noise.
    rng = np.random.default_rng(0)
    h = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
    h = 10 * (h + h.conj().T)
    psi0 = rng.normal(size=6) + 0j
    psi0 /= np.linalg.norm(psi0)
    t = -1j * 2.0

    psi_taylor = _apply_exp_operator(lambda psi: h @ psi, psi0, t)

    psi_exact = hermitian_exponential(h, t) @ psi0
    assert np.allclose(psi_taylor, psi_exact, atol=1e-10, rtol=0)
    psi_unsplit = _apply_exp_operator(lambda psi: h @ psi, psi0, t, max_grow=np.inf)
    assert not np.allclose(psi_unsplit, psi_exact, atol=1e-2, rtol=0)
