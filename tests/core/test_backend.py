from __future__ import annotations

import warnings

import numpy as np
import pytest

import treetn.backend.selection as backend_selection
from treetn import BackendFallbackWarning
from treetn.backend import array_to_backend, normalize_backend_name, resolve_backend


def test_backend_normalization_and_validation() -> None:
    assert normalize_backend_name(" NumPy ") == "numpy"
    assert normalize_backend_name("CuPy") == "cupy"
    assert normalize_backend_name("AUTO") == "auto"

    arr = array_to_backend([1, 2], "numpy", dtype=np.float64)
    assert isinstance(arr, np.ndarray) and arr.dtype == np.float64
    np.testing.assert_array_equal(arr, [1, 2])

    for bad in ("cpu", "gpu"):
        with pytest.raises(ValueError, match="auto"):
            resolve_backend(bad)  # type: ignore[arg-type]
    for bad in ("auto", "gpu"):
        with pytest.raises(ValueError, match="Expected a resolved backend"):
            array_to_backend([1, 2], bad)  # type: ignore[arg-type]


def test_numpy_backend_never_imports_cupy(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_import(name: str):
        raise AssertionError(f"Unexpected import: {name}")

    monkeypatch.setattr(backend_selection.importlib, "import_module", fail_import)
    assert resolve_backend("numpy") == "numpy"


def test_usable_cupy_is_selected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend_selection, "_resolve_cupy", lambda: (object(), None))
    assert resolve_backend("auto") == "cupy"
    assert resolve_backend("cupy") == "cupy"


def test_auto_fallback_warns_once_and_explicit_cupy_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend_selection, "_resolve_cupy", lambda: (None, "test CUDA failure"))
    monkeypatch.setattr(backend_selection, "_warned_auto_fallback", False)

    with pytest.warns(BackendFallbackWarning, match="test CUDA failure"):
        assert resolve_backend("auto") == "numpy"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert resolve_backend("auto") == "numpy"
    assert caught == []

    with pytest.raises(RuntimeError, match="CuPy backend unavailable: test CUDA failure"):
        resolve_backend("cupy")
