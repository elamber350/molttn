from numbers import Integral, Real

import numpy as np


def validate(value, *, dtype=float, ndim=0, shape=None, gt=None, ge=None, lt=None, le=None, finite=True, copy=True, name="value"):
    """Return a real number or NumPy array after checking its type, dimensions and bounds.

    dtype is float or int; integer conversion must be exact. ndim=0 returns a
    Python scalar. Arrays require explicit ndim, and shape may use None for
    unconstrained axes. Arrays are copied by default; copy=False preserves views
    when their dtype already matches. Strings and booleans are rejected.
    finite=False permits infinity, but NaN is always rejected.
    """
    if dtype is not float and dtype is not int:
        raise TypeError("dtype must be float or int.")
    if type(ndim) is not int or ndim < 0:
        raise ValueError("ndim must be a nonnegative integer.")
    if (gt is not None and ge is not None) or (lt is not None and le is not None):
        raise ValueError("Specify only one of gt/ge and one of lt/le.")
    for bound in (gt, ge, lt, le):
        if bound is not None:
            if isinstance(bound, (bool, np.bool_)) or not isinstance(bound, Real):
                raise TypeError("Bounds must be real numbers.")
            if bound != bound:
                raise ValueError("Bounds must not be NaN.")
    lower, upper = gt if gt is not None else ge, lt if lt is not None else le
    if lower is not None and upper is not None and (lower > upper or (lower == upper and (gt is not None or lt is not None))):
        raise ValueError("Lower and upper bounds describe an empty interval.")
    if shape is not None:
        shape = tuple(shape)
        if len(shape) != ndim or any(size is not None and (type(size) is not int or size < 0) for size in shape):
            raise ValueError("shape must contain ndim nonnegative integers or None entries.")

    raw = np.asarray(value)
    if raw.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional, got {raw.ndim} dimensions.")
    if shape is not None and any(expected is not None and expected != actual for expected, actual in zip(shape, raw.shape)):
        raise ValueError(f"{name} must have shape {shape}, got {raw.shape}.")
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real.")

    if ndim == 0:
        scalar = raw.item()
        if isinstance(scalar, (bool, np.bool_)) or not isinstance(scalar, Real):
            raise TypeError(f"{name} must be a real number; strings and booleans are not accepted.")
        if not isinstance(scalar, Integral) and (np.isnan(scalar) or ((finite or dtype is int) and not np.isfinite(scalar))):
            raise ValueError(f"{name} must be finite.")
        try:
            result = dtype(scalar)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{name} cannot be represented as {dtype.__name__}.") from exc
        if dtype is int and result != scalar:
            raise ValueError(f"{name} must be an integer.")
        if dtype is float and not np.isfinite(result) and (finite or isinstance(scalar, Integral) or np.isfinite(scalar)):
            raise ValueError(f"{name} must be finite.")
    else:
        if raw.dtype.kind not in "iuf" or (isinstance(value, (list, tuple)) and any(isinstance(item, (bool, np.bool_)) for item in np.asarray(value, dtype=object).flat)):
            raise TypeError(f"{name} must contain real numbers; strings and booleans are not accepted.")
        if np.any(np.isnan(raw)) or ((finite or dtype is int) and not np.all(np.isfinite(raw))):
            raise ValueError(f"{name} must contain finite values.")
        if dtype is int:
            if np.any(raw != np.trunc(raw)):
                raise ValueError(f"{name} must contain integers.")
            limits = np.iinfo(int)
            if np.any(raw < limits.min) or np.any(raw >= int(limits.max) + 1):
                raise ValueError(f"{name} contains values outside the integer dtype range.")
        with np.errstate(over="ignore", invalid="ignore"):
            result = np.array(raw, dtype=dtype, copy=True) if copy else np.asarray(raw, dtype=dtype)
        if dtype is float and np.any(np.isfinite(raw) & ~np.isfinite(result)):
            raise ValueError(f"{name} contains values outside the float dtype range.")

    for bound, comparison, symbol in ((gt, np.greater, ">"), (ge, np.greater_equal, ">="), (lt, np.less, "<"), (le, np.less_equal, "<=")):
        if bound is not None and not np.all(comparison(result, bound)):
            raise ValueError(f"{name} must be {symbol} {bound}.")
    return result
