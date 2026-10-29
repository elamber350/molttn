import numpy as np


def identity(dim: int) -> np.ndarray:
    return np.eye(dim, dtype=np.complex128)


def bosonic_annihilation(fock_dim: int) -> np.ndarray:
    op = np.zeros((fock_dim, fock_dim), dtype=np.complex128)
    indices = np.arange(1, fock_dim)
    op[indices - 1, indices] = np.sqrt(indices)
    return op


def bosonic_creation(fock_dim: int) -> np.ndarray:
    return bosonic_annihilation(fock_dim).conj().T


def bosonic_number(fock_dim: int) -> np.ndarray:
    return np.diag(np.arange(fock_dim, dtype=np.complex128))


def bosonic_position(fock_dim: int) -> np.ndarray:
    a = bosonic_annihilation(fock_dim)
    adag = a.conj().T
    return a + adag


def bosonic_number_squared(fock_dim: int) -> np.ndarray:
    return np.diag(np.arange(fock_dim, dtype=np.complex128) ** 2)


def bosonic_nonvacuum_projector(fock_dim: int) -> np.ndarray:
    """Project out the vacuum ground state: 1 - |0><0|."""
    operator = np.eye(fock_dim, dtype=np.complex128)
    operator[0, 0] = 0.0
    return operator


def bosonic_edge_projector(fock_dim: int, *, fock_edge_offset: int) -> np.ndarray:
    """Project onto the state at 'fock_dim - 1 - fock_edge_offset'."""
    if fock_edge_offset >= fock_dim == 1:
        # Inactive chain site; configured dimensions are checked in build_fock_site_ops.
        return np.zeros((1, 1), dtype=np.complex128)
    if fock_edge_offset >= fock_dim:
        raise ValueError(f"fock_edge_offset={fock_edge_offset} must be smaller than the Fock dimension ({fock_dim}).")
    operator = np.zeros((fock_dim, fock_dim), dtype=np.complex128)
    operator[-1 - fock_edge_offset, -1 - fock_edge_offset] = 1.0
    return operator


__all__ = [
    "bosonic_annihilation",
    "bosonic_creation",
    "bosonic_edge_projector",
    "bosonic_nonvacuum_projector",
    "bosonic_number",
    "bosonic_number_squared",
    "bosonic_position",
    "identity",
]
