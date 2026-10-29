"""NumPy-only dense references, independent of the TDVP propagator."""

import numpy as np


def hermitian_exponential(hamiltonian, factor):
    """Compute exp(factor * H) by diagonalizing a Hermitian H."""
    hamiltonian = np.asarray(hamiltonian, dtype=np.complex128)
    np.testing.assert_allclose(hamiltonian, hamiltonian.conj().T, atol=1e-14, rtol=0)
    energies, vectors = np.linalg.eigh(hamiltonian)
    return (vectors * np.exp(factor * energies)) @ vectors.conj().T
