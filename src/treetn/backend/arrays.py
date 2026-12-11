from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

from .selection import ResolvedBackendName, _import_cupy

# Keep cupy optional at runtime; Array used only as an annotation
# TYPE_CHECKING is a boolean from typing which is false at runtime but true for type checkers
if TYPE_CHECKING:
    import cupy as cp

    Array: TypeAlias = np.ndarray | cp.ndarray
else:
    Array: TypeAlias = Any


def is_cupy_array(val: object) -> bool:
    return type(val).__module__.split(".", 1)[0] == "cupy"


def array_module(*vals: object) -> Any:
    """Return cp if any args are cupy objects, otherwise np."""
    if any(is_cupy_array(val) for val in vals):
        return _import_cupy()
    return np


def array_backend(val: object) -> ResolvedBackendName:
    return "cupy" if is_cupy_array(val) else "numpy"


def to_numpy(val: object, *, dtype: object | None = None) -> np.ndarray:
    return np.asarray(val.get() if is_cupy_array(val) else val, dtype=dtype)


def array_to_backend(val: object, backend: ResolvedBackendName, *, dtype: object | None = None) -> Array:
    """Convert array to a given backend."""
    if backend == "cupy":
        return _import_cupy().asarray(val, dtype=dtype)
    if backend == "numpy":
        return np.asarray(to_numpy(val), dtype=dtype)
    raise ValueError(f"Expected a resolved backend ('numpy' or 'cupy'), got {backend!r}.")


__all__ = ["Array", "array_module", "array_backend", "is_cupy_array", "array_to_backend", "to_numpy"]
