"""Sparse diagonal contractions for non-branching sites whose local operators occupy few diagonals (e.g. bosonic Fock sites).

A non-branching site has a parent (a unit dummy at the root) and at most one child, so its TNO tensor is W[p, q, O, I],
with a unit q added at leaves. When W[p, q] is nonzero only on a few diagonals I - O = offset, contracting it densely
wastes O(d^2) work per (p, q) block. Storing the diagonals D[p, q, i, O] = W[p, q, O, O + offsets[i]] instead lets the
physical leg be applied in O(d) per block.

Following networks._einsum, a/A and b/B label the parent and child ket/bra state bonds; p/q label the operator
bonds, and I/O label physical input/output. The generic sparse diagonal application uses j/k for its supplied operator
output/input axes, i for the stored diagonal, and Z for a flattened pair of state-bond axes.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..backend import Array, array_module, is_cupy_array, to_numpy
from .tensor_product_trees import TreeTNO
from .topology import Site, TreeTopology


@dataclass(frozen=True)
class _SparseDiagonalSiteTensor:
    """Diagonal representation of one non-branching TNO tensor."""

    diagonals: Array  # D[p, q, i, O]
    offsets: tuple[int, ...]
    offsets_array: Array  # int32 copy of offsets on the diagonals' backend


def _sparse_diagonal_form(w_tensor: Array) -> _SparseDiagonalSiteTensor | None:
    """Return the diagonals of W[p, q, O, I], or None if it occupies more than d / 2 diagonals."""
    if w_tensor.ndim != 4:
        return None
    xp = array_module(w_tensor)
    d = w_tensor.shape[-1]
    rows, cols = np.nonzero(to_numpy(xp.any(w_tensor != 0, axis=(0, 1))))
    offsets = tuple(int(offset) for offset in np.unique(cols - rows))
    # Storage heuristic: require at least a factor-of-two reduction over dense W.
    if not offsets or 2 * len(offsets) > d:
        return None
    diagonals = xp.zeros((*w_tensor.shape[:2], len(offsets), d), dtype=w_tensor.dtype)
    for i, offset in enumerate(offsets):
        # diagonal(offset)[k] is W[k, k + offset] for offset >= 0, else W[k - offset, k]; place it at output row O.
        start = max(-offset, 0)
        diagonals[:, :, i, start : start + d - abs(offset)] = xp.diagonal(w_tensor, offset, axis1=-2, axis2=-1)
    return _SparseDiagonalSiteTensor(diagonals=diagonals, offsets=offsets, offsets_array=xp.asarray(offsets, dtype=xp.int32))


def _site_sparse_diagonal_form(topology: TreeTopology, tno: TreeTNO, site: Site) -> _SparseDiagonalSiteTensor | None:
    """Sparse diagonal form of the TNO tensor at a site with at most one child, else None."""
    children = topology.children_of(site)
    if len(children) > 1:
        return None
    w_tensor = tno.site_tensors[site]
    return _sparse_diagonal_form(w_tensor if children else w_tensor[:, None])


@lru_cache(maxsize=1)
def _cupy_sparse_diagonal_kernel():
    from cupy import ElementwiseKernel

    return ElementwiseKernel(
        "raw complex128 t, raw complex128 diagonals, raw int32 offsets, int64 n_in, int64 n_offsets, int64 flat_dim, int64 d",
        "complex128 u",
        """
        const long long O = i % d;
        const long long Z = (i / d) % flat_dim;
        const long long out = i / (d * flat_dim);
        complex<double> acc = 0;
        for (long long in_bond = 0; in_bond < n_in; ++in_bond) {
            for (long long j = 0; j < n_offsets; ++j) {
                const long long I = O + offsets[j];
                if (I >= 0 && I < d) {
                    acc += diagonals[((out * n_in + in_bond) * n_offsets + j) * d + O] * t[(in_bond * flat_dim + Z) * d + I];
                }
            }
        }
        u = acc;
        """,
        "treetn_sparse_diagonal_apply",
    )


def _apply_sparse_diagonal(t: Array, diagonals: Array, sparse_diagonal: _SparseDiagonalSiteTensor) -> Array:
    """Return u[j, Z, O] = sum_{k, i} diagonals[j, k, i, O] * t[k, Z, O + offsets[i]] (out-of-range terms vanish).

    j/k label the supplied operator output/input axes, and i enumerates the stored diagonals.
    Z combines (a, B) for the site matvec and contraction toward the parent, or (A, b) toward the child; each Z is processed independently.
    Toward the child, 'diagonals' swaps the parent/child bond axes of 'sparse_diagonal.diagonals'; 'sparse_diagonal' supplies only the unchanged physical offsets.
    """
    xp = array_module(t, diagonals)
    n_out, n_in, n_offsets, d = diagonals.shape
    flat_dim = t.shape[1]
    if is_cupy_array(t) and t.dtype == diagonals.dtype == xp.complex128:
        u = xp.empty((n_out, flat_dim, d), dtype=xp.complex128)
        # asarray accepts a NumPy TNO with a CuPy state, as cupy.einsum does on the dense path.
        diagonals, offsets_array = xp.ascontiguousarray(xp.asarray(diagonals)), xp.asarray(sparse_diagonal.offsets_array)
        _cupy_sparse_diagonal_kernel()(xp.ascontiguousarray(t), diagonals, offsets_array, n_in, n_offsets, flat_dim, d, u)
        return u
    u = xp.zeros((n_out, flat_dim, d), dtype=xp.result_type(t, diagonals))
    for i, offset in enumerate(sparse_diagonal.offsets):
        lo, hi = max(-offset, 0), min(d, d - offset)
        u[:, :, lo:hi] += xp.einsum("jkO,kZO->jZO", diagonals[:, :, i, lo:hi], t[:, :, lo + offset : hi + offset], optimize=True)
    return u


def _apply_toward_parent(child_env: Array | None, sparse_diagonal: _SparseDiagonalSiteTensor, a_tensor: Array) -> Array:
    """W[p, q, O, I] a_tensor[a, b, I] child_env[B, q, b] -> [p, a, B, O]; a leaf passes a_tensor[a, I] and child_env=None."""
    xp = array_module(a_tensor)
    parent_dim, d = a_tensor.shape[0], a_tensor.shape[-1]
    if child_env is None:
        child_env = xp.ones((1, 1, 1), dtype=a_tensor.dtype)
    child_contracted = xp.einsum("abI,Bqb->qaBI", a_tensor.reshape(parent_dim, -1, d), child_env, optimize=True)
    child_out_dim = child_contracted.shape[2]
    child_contracted = child_contracted.reshape(child_contracted.shape[0], parent_dim * child_out_dim, d)
    sparse_diagonal_output = _apply_sparse_diagonal(child_contracted, sparse_diagonal.diagonals, sparse_diagonal)
    return sparse_diagonal_output.reshape(-1, parent_dim, child_out_dim, d)


def _sparse_diagonal_site_matvec(parent_env: Array, child_env: Array | None, sparse_diagonal: _SparseDiagonalSiteTensor, a_tensor: Array) -> Array:
    """H_eff a: parent_env[A, p, a] W[p, q, O, I] a_tensor[a, b, I] child_env[B, q, b] -> [A, B, O] ([A, O] at a leaf)."""
    xp = array_module(a_tensor)
    sparse_diagonal_output = _apply_toward_parent(child_env, sparse_diagonal, a_tensor)
    return xp.einsum("Apa,paBO->ABO", parent_env, sparse_diagonal_output, optimize=True).reshape(a_tensor.shape)


def _sparse_diagonal_env_toward_parent(child_env: Array | None, sparse_diagonal: _SparseDiagonalSiteTensor, a_tensor: Array) -> Array:
    """a_tensor*[A, B, O] W[p, q, O, I] a_tensor[a, b, I] child_env[B, q, b] -> [A, p, a]; a leaf passes child_env=None."""
    xp = array_module(a_tensor)
    sparse_diagonal_output = _apply_toward_parent(child_env, sparse_diagonal, a_tensor)
    return xp.einsum("ABO,paBO->Apa", a_tensor.conj().reshape(sparse_diagonal_output.shape[1:]), sparse_diagonal_output, optimize=True)


def _sparse_diagonal_env_toward_child(parent_env: Array, sparse_diagonal: _SparseDiagonalSiteTensor, a_tensor: Array) -> Array:
    """a_tensor*[A, B, O] W[p, q, O, I] a_tensor[a, b, I] parent_env[A, p, a] -> [B, q, b]."""
    xp = array_module(a_tensor)
    _, child_dim, d = a_tensor.shape
    parent_contracted = xp.einsum("Apa,abI->pAbI", parent_env, a_tensor, optimize=True)
    parent_out_dim = parent_contracted.shape[1]
    parent_contracted = parent_contracted.reshape(parent_contracted.shape[0], parent_out_dim * child_dim, d)
    diagonals_toward_child = sparse_diagonal.diagonals.transpose(1, 0, 2, 3)
    sparse_diagonal_output = _apply_sparse_diagonal(parent_contracted, diagonals_toward_child, sparse_diagonal)
    sparse_diagonal_output = sparse_diagonal_output.reshape(-1, parent_out_dim, child_dim, d)
    return xp.einsum("ABO,qAbO->Bqb", a_tensor.conj(), sparse_diagonal_output, optimize=True)
