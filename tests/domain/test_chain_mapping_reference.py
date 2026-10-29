import numpy as np
import pytest

from chain_mapping.chain_coeffs import build_chain, eigvals_to_jacobi


@pytest.mark.parametrize("count", [2, 5, 19])
def test_jacobi_reconstructs_nodes_and_weights(count):
    rng = np.random.default_rng(923)
    freqs = np.sort(rng.uniform(-0.01, 0.03, count))
    weights = rng.uniform(1e-7, 1e-5, count)
    diagonal, offdiag = eigvals_to_jacobi(freqs, weights, n_coeffs=count)
    matrix = np.diag(diagonal) + np.diag(offdiag, 1) + np.diag(offdiag, -1)
    eigenvals, eigenvectors = np.linalg.eigh(matrix)
    np.testing.assert_allclose(eigenvals, freqs, atol=2e-16, rtol=1e-12)
    np.testing.assert_allclose(eigenvectors[0] ** 2 * sum(weights), weights, atol=1e-17, rtol=1e-10)
    # Truncating the algorithm must give the same leading Jacobi block.
    short_diagonal, short_offdiag = eigvals_to_jacobi(freqs, weights, n_coeffs=min(count, 3))
    np.testing.assert_allclose(short_diagonal, diagonal[:3], atol=1e-16)
    np.testing.assert_allclose(short_offdiag, offdiag[:2], atol=1e-16)


def test_linear_cross_measure_terminates_at_second_site():
    freqs = np.linspace(0.001, 0.006, 6)
    weights = np.array([1, 2, 3, 2, 1, 4]) * 1e-6
    chain = build_chain(freqs, weights, n_coeffs=6, anchor="D1", lrc_coords=("D2",), coupled_weights_channels=(weights * freqs,), temp_K=0.0)
    expected = chain.nnc_prof[0] * np.concatenate(([chain.ose_prof[0], chain.nnc_prof[1]], np.zeros(4)))
    np.testing.assert_allclose(chain.lrc_profs[0], expected, atol=1e-18)
