from collections.abc import Callable
from functools import lru_cache, partial
from itertools import count

from ..backend import Array, array_module, is_cupy_array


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


def _apply_exp_operator(operator: Callable[[Array], Array], initial_tensor: Array, time: complex, *, tol: float = 1e-12, max_terms: int = 1000, max_grow: float = 1e3) -> Array:
    """Truncated Taylor approximant to exp(time * operator) applied to 'initial_tensor'.

    Args:
        operator: Function that applies the operator to an array.
        initial_tensor: Tensor before the Taylor expansion begins.
        time: Exponential time argument.
        tol: Relative termination tolerance for the final Taylor term;
        if the successive term's norm is < tol * current tensor norm, the truncation is considered converged.
        max_terms: Upper limit on the number of Taylor terms; stops a NaN/inf state from looping forever.
        max_grow: If a term's norm exceeds this multiple of the initial norm, rounding error in the
        cancelling terms (~1e-16 * largest term) would spoil the result, so the step is split into
        two half steps, recursively, until each stays below this bound.
    """
    result_tensor = initial_tensor.copy()
    taylor_term = result_tensor.copy()
    xp = array_module(result_tensor)
    cupy_norms = _cupy_taylor_norms_kernel() if is_cupy_array(result_tensor) else None
    grow_limit = max_grow * float(xp.linalg.norm(initial_tensor))

    for order in count():
        if order >= max_terms:
            raise RuntimeError(f"Taylor-series exp didn't converge within {max_terms} terms (non-finite state or too large a time step).")
        taylor_term = (time / (order + 1)) * operator(taylor_term)
        result_tensor = result_tensor + taylor_term
        if cupy_norms is not None and taylor_term.shape == result_tensor.shape and taylor_term.dtype == result_tensor.dtype == xp.complex128:
            norms = complex(cupy_norms(taylor_term, result_tensor).item())
            term_norm, result_norm = norms.real, norms.imag
        else:
            term_norm, result_norm = float(xp.linalg.norm(taylor_term)), float(xp.linalg.norm(result_tensor))
        if grow_limit < term_norm < float("inf"):
            half = partial(_apply_exp_operator, operator, time=time / 2, tol=tol, max_terms=max_terms, max_grow=max_grow)
            return half(half(initial_tensor))
        if term_norm <= tol * result_norm:
            return result_tensor
