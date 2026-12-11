from collections.abc import Callable, Hashable, MutableMapping
from functools import lru_cache, partial

import numpy as np

from ..backend import Array, array_module, is_cupy_array, to_numpy


@lru_cache(maxsize=1)
def _cupy_taylor_norms_kernel():
    """Fused (||term||, ||result||), packed into one complex number so a single host sync reads both."""
    from cupy import ReductionKernel

    return ReductionKernel(
        "complex128 term, complex128 result",
        "complex128 norms",
        "make_double2(term.real()*term.real()+term.imag()*term.imag(), result.real()*result.real()+result.imag()*result.imag())",
        "make_double2(a.x+b.x, a.y+b.y)",
        "norms = complex<double>(sqrt(a.x), sqrt(a.y))",
        "make_double2(0., 0.)",
        "treetn_taylor_norms",
        reduce_type="double2",
    )


def _apply_exp_operator(
    operator: Callable[[Array], Array],
    initial_tensor: Array,
    time: complex,
    *,
    tol: float = 1e-12,
    max_terms: int = 1000,
    max_term_norm_ratio: float = 1e3,
    term_counts: MutableMapping[Hashable, int] | None = None,
    key: Hashable = None,
) -> Array:
    """Truncated Taylor approximant to exp(time * operator) applied to 'initial_tensor'.

    Args:
        operator: Function that applies the operator to an array.
        initial_tensor: Tensor before the Taylor expansion begins.
        time: Exponential time argument.
        tol: Relative termination tolerance for the final Taylor term; if the successive term's norm is < tol * current tensor norm, the truncation is considered converged.
        max_terms: Upper limit on the number of Taylor terms; stops a NaN/inf state from looping forever.
        max_term_norm_ratio: If a term's norm exceeds this multiple of the initial norm, rounding error in the cancelling terms (~1e-16 * largest term) would spoil the result,
        so the step is split into two half steps, recursively, until each stays below this bound.
        term_counts: Optional record of how many terms each call site needed last time.
        A recorded count is summed before the first convergence check, so the norms are read from the device once instead of after every term; the record is then updated.
        key: Call-site identifier for 'term_counts'.
    """
    result_tensor = initial_tensor.copy()
    taylor_term = initial_tensor
    xp = array_module(result_tensor)
    cupy_norms = _cupy_taylor_norms_kernel() if is_cupy_array(result_tensor) else None

    def packed_norms(term: Array, result: Array) -> Array:
        """(||term||, ||result||) as one complex scalar, left on the device until the next check."""
        if cupy_norms is not None and term.shape == result.shape and term.dtype == result.dtype == xp.complex128:
            return cupy_norms(term, result)
        return xp.linalg.norm(term) + 1j * xp.linalg.norm(result)

    # Index 0 carries ||initial_tensor|| for the growth limit; each later entry is one term's packed norms.
    pending = [xp.linalg.norm(initial_tensor) + 0j]
    grow_limit = None
    check_at = term_counts.get(key, 1) if term_counts is not None else 1
    order = 0
    while True:
        if order >= max_terms:
            raise RuntimeError(f"Taylor-series exp didn't converge within {max_terms} terms (non-finite state or too large a time step).")
        taylor_term = (time / (order + 1)) * operator(taylor_term)
        result_tensor = result_tensor + taylor_term
        order += 1
        pending.append(packed_norms(taylor_term, result_tensor))
        if order < check_at:
            continue

        norms = to_numpy(xp.stack(pending))  # the only host sync
        pending = []
        if grow_limit is None:
            grow_limit, norms = max_term_norm_ratio * norms[0].real, norms[1:]
        term_norms, result_norms = norms.real, norms.imag
        converged = np.flatnonzero(term_norms <= tol * result_norms)
        stop = converged[0] + 1 if converged.size else len(norms)
        if np.any((term_norms[:stop] > grow_limit) & (term_norms[:stop] < np.inf)):
            half = partial(_apply_exp_operator, operator, time=time / 2, tol=tol, max_terms=max_terms, max_term_norm_ratio=max_term_norm_ratio)
            return half(half(initial_tensor))
        if converged.size:
            if term_counts is not None:
                term_counts[key] = order - len(norms) + stop
            return result_tensor
