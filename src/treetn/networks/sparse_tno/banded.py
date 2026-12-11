"""Contractions at a non-branching site whose TNO tensor is banded in the physical indices.

A non-branching site has a parent (a unit dummy at the root) and at most one child, so its TNO tensor is W[p, q, O, I], with a unit q added at leaves.
Its contractions apply the physical leg in O(d) per (p, q) block instead of O(d^2).
These contractions apply to sites stored as a BandedTensor; dense sites use the dense einsum.

Following networks._einsum, a/A and b/B label the parent and child ket/bra state bonds; p/q label the operator bonds, and I/O label physical input/output.
The generic banded application uses j/k for its supplied operator output/input axes, i for the stored diagonal, and Z for a flattened pair of state-bond axes.
"""

from functools import lru_cache

from ...backend import Array, array_module, is_cupy_array
from ..tensor_product_trees import BandedTensor


def _pq_diagonals(banded: BandedTensor) -> Array:
    """diagonals[p, q, i, O] of a non-branching site, with a unit q added at a leaf."""
    return banded.diagonals if banded.ndim == 4 else banded.diagonals[:, None]


@lru_cache(maxsize=1)
def _cupy_banded_kernel():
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
        "treetn_banded_apply",
    )


def _apply_banded(t: Array, diagonals: Array, banded: BandedTensor) -> Array:
    """Return u[j, Z, O] = sum_{k, i} diagonals[j, k, i, O] * t[k, Z, O + offsets[i]] (out-of-range terms vanish).

    j/k label the supplied operator output/input axes, and i enumerates the stored diagonals.
    Z combines (a, B) for H_eff and the contraction toward the parent, or (A, b) toward the child; each Z is processed independently.
    'diagonals' is the site's diagonals[p, q, i, O], with p/q swapped toward the child; 'banded' supplies only the unchanged physical offsets.
    """
    xp = array_module(t, diagonals)
    n_out, n_in, n_offsets, d = diagonals.shape
    flat_dim = t.shape[1]
    if is_cupy_array(t) and t.dtype == diagonals.dtype == xp.complex128:
        u = xp.empty((n_out, flat_dim, d), dtype=xp.complex128)
        # asarray accepts a NumPy TNO with a CuPy state, as cupy.einsum does on the dense path.
        diagonals, offsets_array = xp.ascontiguousarray(xp.asarray(diagonals)), xp.asarray(banded.offsets_array)
        _cupy_banded_kernel()(xp.ascontiguousarray(t), diagonals, offsets_array, n_in, n_offsets, flat_dim, d, u)
        return u
    u = xp.zeros((n_out, flat_dim, d), dtype=xp.result_type(t, diagonals))
    for i, offset in enumerate(banded.offsets):
        lo, hi = max(-offset, 0), min(d, d - offset)
        u[:, :, lo:hi] += xp.einsum("jkO,kZO->jZO", diagonals[:, :, i, lo:hi], t[:, :, lo + offset : hi + offset], optimize=True)
    return u


def _apply_toward_parent(child_env: Array | None, banded: BandedTensor, a_tensor: Array) -> Array:
    """W[p, q, O, I] a_tensor[a, b, I] child_env[B, q, b] -> [p, a, B, O]; a leaf passes a_tensor[a, I] and child_env=None."""
    xp = array_module(a_tensor)
    parent_dim, d = a_tensor.shape[0], a_tensor.shape[-1]
    if child_env is None:
        child_env = xp.ones((1, 1, 1), dtype=a_tensor.dtype)
    child_contracted = xp.einsum("abI,Bqb->qaBI", a_tensor.reshape(parent_dim, -1, d), child_env, optimize=True)
    child_out_dim = child_contracted.shape[2]
    child_contracted = child_contracted.reshape(child_contracted.shape[0], parent_dim * child_out_dim, d)
    banded_output = _apply_banded(child_contracted, _pq_diagonals(banded), banded)
    return banded_output.reshape(-1, parent_dim, child_out_dim, d)


def _apply_banded_site_effective_ham(parent_env: Array, child_env: Array | None, banded: BandedTensor, a_tensor: Array) -> Array:
    """H_eff a: parent_env[A, p, a] W[p, q, O, I] a_tensor[a, b, I] child_env[B, q, b] -> [A, B, O] ([A, O] at a leaf)."""
    xp = array_module(a_tensor)
    banded_output = _apply_toward_parent(child_env, banded, a_tensor)
    return xp.einsum("Apa,paBO->ABO", parent_env, banded_output, optimize=True).reshape(a_tensor.shape)


def _compute_banded_awa_env_toward_parent(child_env: Array | None, banded: BandedTensor, a_tensor: Array) -> Array:
    """a_tensor*[A, B, O] W[p, q, O, I] a_tensor[a, b, I] child_env[B, q, b] -> [A, p, a]; a leaf passes child_env=None."""
    xp = array_module(a_tensor)
    banded_output = _apply_toward_parent(child_env, banded, a_tensor)
    return xp.einsum("ABO,paBO->Apa", a_tensor.conj().reshape(banded_output.shape[1:]), banded_output, optimize=True)


def _compute_banded_awa_env_toward_child(parent_env: Array, banded: BandedTensor, a_tensor: Array) -> Array:
    """a_tensor*[A, B, O] W[p, q, O, I] a_tensor[a, b, I] parent_env[A, p, a] -> [B, q, b]."""
    xp = array_module(a_tensor)
    _, child_dim, d = a_tensor.shape
    parent_contracted = xp.einsum("Apa,abI->pAbI", parent_env, a_tensor, optimize=True)
    parent_out_dim = parent_contracted.shape[1]
    parent_contracted = parent_contracted.reshape(parent_contracted.shape[0], parent_out_dim * child_dim, d)
    banded_output = _apply_banded(parent_contracted, _pq_diagonals(banded).transpose(1, 0, 2, 3), banded)
    banded_output = banded_output.reshape(-1, parent_out_dim, child_dim, d)
    return xp.einsum("ABO,qAbO->Bqb", a_tensor.conj(), banded_output, optimize=True)
