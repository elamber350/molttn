import numpy as np
import pytest

from tests._dense_reference import hermitian_exponential


@pytest.mark.parametrize("factor", [-0.3j, -0.3, 0.0])
def test_hermitian_exponential_matches_analytic_pauli_y(factor):
    h = np.array([[0, -1j], [1j, 0]])
    expected = np.cosh(factor) * np.eye(2) + np.sinh(factor) * h
    np.testing.assert_allclose(hermitian_exponential(h, factor), expected, atol=1e-14, rtol=0)
