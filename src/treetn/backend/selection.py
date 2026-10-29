import importlib
import warnings
from typing import Any, Literal, TypeAlias, cast

BackendName: TypeAlias = Literal["auto", "numpy", "cupy"]
ResolvedBackendName: TypeAlias = Literal["numpy", "cupy"]

_BACKEND_NAMES = frozenset({"auto", "numpy", "cupy"})
_warned_auto_fallback = False


class BackendFallbackWarning(RuntimeWarning):
    """Warning emitted when 'auto' CuPy selection falls back to NumPy."""


def normalize_backend_name(backend: str) -> BackendName:
    """Normalize and validate 'backend' to "auto", "numpy", or "cupy"."""
    normalized = str(backend).strip().lower()
    if normalized not in _BACKEND_NAMES:
        raise ValueError(f"{backend!r} is not one of the supported backends: {sorted(_BACKEND_NAMES)}.")
    return cast(BackendName, normalized)


def _import_cupy() -> Any:
    return importlib.import_module("cupy")


def _resolve_cupy() -> tuple[Any | None, str | None]:
    try:
        cupy = _import_cupy()
    except Exception as exc:
        return None, f"CuPy could not be imported: {exc}"

    try:
        device_count = int(cupy.cuda.runtime.getDeviceCount())
    except Exception as exc:
        return None, f"CUDA init failed: {exc}"
    if device_count < 1:
        return None, "No available CUDA devices"
    return cupy, None


def resolve_backend(backend: BackendName = "auto") -> ResolvedBackendName:
    """Resolve backend request to "numpy" or "cupy"."""
    requested = normalize_backend_name(backend)
    if requested == "numpy":
        return "numpy"

    _, unavailable_reason = _resolve_cupy()
    if unavailable_reason is None:
        return "cupy"
    if requested == "cupy":
        raise RuntimeError(f"CuPy backend unavailable: {unavailable_reason}.")

    global _warned_auto_fallback
    if not _warned_auto_fallback:
        warnings.warn(f"CuPy backend unavailable: {unavailable_reason}.", BackendFallbackWarning, stacklevel=2)
        _warned_auto_fallback = True
    return "numpy"


def _report_backend(backend: ResolvedBackendName) -> None:
    print(f"Backend: {backend}", flush=True)
    if backend == "cupy":
        from cupy._core import _accelerator

        accelerators = set(_accelerator.get_reduction_accelerators()) | set(_accelerator.get_routine_accelerators())
        print(f"Accelerators enabled: CUB={_accelerator.ACCELERATOR_CUB in accelerators}, cuTENSOR={_accelerator.ACCELERATOR_CUTENSOR in accelerators}", flush=True)


__all__ = ["BackendFallbackWarning", "BackendName", "ResolvedBackendName", "normalize_backend_name", "resolve_backend"]
