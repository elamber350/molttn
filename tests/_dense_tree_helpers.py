from __future__ import annotations

from functools import reduce

import numpy as np

from treetn.networks import BandedTensor, TreeTNO, TreeTNS


def kron_all(factors: list[np.ndarray]) -> np.ndarray:
    """Return the Kronecker product of factors in subsystem order."""
    return reduce(np.kron, factors)


def dense_state_from_tns(tns: TreeTNS) -> np.ndarray:
    """Contract a tree-TNS into a dense state vector in subtree Kronecker order."""
    topo = tns.topology

    def _rec(site: str):
        tensor = np.asarray(tns.site_tensors[site], dtype=np.complex128)
        children = topo.children_of(site)
        child_maps = [_rec(child) for child in children]
        states: list[np.ndarray] = []
        for parent_idx in range(tensor.shape[0]):
            if not children:
                states.append(np.asarray(tensor[parent_idx], dtype=np.complex128))
                continue
            acc: np.ndarray | None = None
            child_dims = [child_map["parent_dim"] for child_map in child_maps]
            for child_idxs in np.ndindex(*child_dims):
                local = np.asarray(tensor[(parent_idx, *child_idxs)], dtype=np.complex128)
                factors = [local] + [
                    np.asarray(child_maps[idx]["states"][child_idxs[idx]], dtype=np.complex128)
                    for idx in range(len(children))
                ]
                term = kron_all(factors)
                acc = term if acc is None else acc + term
            if acc is None:
                raise RuntimeError("Failed to build dense state for site without child contributions.")
            states.append(acc)
        return {"states": states, "parent_dim": tensor.shape[0]}

    return np.asarray(_rec(topo.root)["states"][0], dtype=np.complex128)


def dense_matrix_from_tno(tno: TreeTNO) -> np.ndarray:
    """Contract a tree-TNO into its dense operator matrix."""
    if hasattr(tno, "topology"):
        topo = tno.topology

        def _children(site: str) -> tuple[str, ...]:
            return topo.children_of(site)

        def _tensor(site: str) -> np.ndarray:
            tensor = tno.site_tensors[site]
            return np.asarray(tensor.todense() if isinstance(tensor, BandedTensor) else tensor, dtype=np.complex128)

        root = topo.root
    else:
        tree = tno.tree

        def _children(site: int) -> tuple[int, ...]:
            return tuple(tree[site].children)

        def _tensor(site: int) -> np.ndarray:
            return np.asarray(tno[site], dtype=np.complex128)

        root = tree.find_head_node()

    def _rec(site):
        tensor = _tensor(site)
        children = _children(site)
        child_maps = [_rec(child) for child in children]
        ops: list[np.ndarray] = []
        for parent_idx in range(tensor.shape[0]):
            if not children:
                ops.append(np.asarray(tensor[parent_idx], dtype=np.complex128))
                continue
            acc: np.ndarray | None = None
            child_dims = [child_map["parent_dim"] for child_map in child_maps]
            for child_idxs in np.ndindex(*child_dims):
                local = np.asarray(tensor[(parent_idx, *child_idxs)], dtype=np.complex128)
                factors = [local] + [
                    np.asarray(child_maps[idx]["ops"][child_idxs[idx]], dtype=np.complex128)
                    for idx in range(len(children))
                ]
                term = kron_all(factors)
                acc = term if acc is None else acc + term
            if acc is None:
                raise RuntimeError("Failed to build dense operator for site without child contributions.")
            ops.append(acc)
        return {"ops": ops, "parent_dim": tensor.shape[0]}

    return np.asarray(_rec(root)["ops"][0], dtype=np.complex128)


def exact_evolution(H: np.ndarray, psi0: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Compute exact time evolution by diagonalizing a Hermitian Hamiltonian.

    Args:
        H: Hamiltonian matrix.
        psi0: Initial state vector.
        times: Times at which to evaluate the state.

    Returns:
        State vectors with leading time axis.
    """
    eigvals, evecs = np.linalg.eigh(np.asarray(H, dtype=np.complex128))
    coeff0 = evecs.conj().T @ np.asarray(psi0, dtype=np.complex128)
    states = []
    for time in np.asarray(times, dtype=np.float64):
        states.append(evecs @ (np.exp(-1j * eigvals * time) * coeff0))
    return np.asarray(states, dtype=np.complex128)


def align_global_phase(reference: np.ndarray, trial: np.ndarray) -> np.ndarray:
    """Return a copy of 'trial' aligned to 'reference' by global phase."""
    overlap = np.vdot(reference, trial)
    if abs(overlap) == 0.0:
        return np.asarray(trial, dtype=np.complex128)
    return np.asarray(trial * np.exp(-1j * np.angle(overlap)), dtype=np.complex128)
