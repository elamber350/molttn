from __future__ import annotations

import inspect
import warnings

import numpy as np
import pytest

import treetn.backend.selection as backend_selection
from treetn import BackendFallbackWarning, evolve
from treetn.backend import array_to_backend, normalize_backend_name, resolve_backend


def test_public_evolution_entrypoint_defaults_to_auto() -> None:
    assert inspect.signature(evolve).parameters["backend"].default == "auto"


def test_numpy_backend_never_attempts_to_import_cupy(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_import(name: str):
        raise AssertionError(f"Unexpected import: {name}")

    monkeypatch.setattr(backend_selection.importlib, "import_module", fail_import)
    assert resolve_backend("numpy") == "numpy"


@pytest.mark.parametrize("backend", ["cpu", "gpu", "accelerator"])
def test_invalid_backend_is_rejected(backend: str) -> None:
    with pytest.raises(ValueError) as caught:
        resolve_backend(backend)  # type: ignore[arg-type]
    message = str(caught.value)
    assert backend in message
    assert all(name in message for name in ("auto", "numpy", "cupy"))


@pytest.mark.parametrize("backend,expected", [(" NumPy ", "numpy"), ("CuPy", "cupy"), ("AUTO", "auto")])
def test_backend_normalization_uses_library_names(backend: str, expected: str) -> None:
    assert normalize_backend_name(backend) == expected


@pytest.mark.parametrize("backend", ["auto", "cupy"])
def test_usable_cupy_is_selected(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend_selection, "_resolve_cupy", lambda: (object(), None))
    assert resolve_backend(backend) == "cupy"  # type: ignore[arg-type]


def test_array_conversion_to_numpy() -> None:
    actual = array_to_backend([1, 2], "numpy", dtype=np.float64)
    assert isinstance(actual, np.ndarray)
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual, [1, 2])


@pytest.mark.parametrize("backend", ["cpu", "gpu", "auto", "accelerator"])
def test_array_conversion_rejects_unresolved_or_unknown_backends(backend: str) -> None:
    with pytest.raises(ValueError, match="Expected a resolved backend"):
        array_to_backend([1, 2], backend)  # type: ignore[arg-type]


def test_auto_fallback_warns_only_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend_selection, "_resolve_cupy", lambda: (None, "test CUDA failure"))
    monkeypatch.setattr(backend_selection, "_warned_auto_fallback", False)

    with pytest.warns(BackendFallbackWarning, match="test CUDA failure"):
        assert resolve_backend("auto") == "numpy"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert resolve_backend("auto") == "numpy"
    assert caught == []


def test_explicit_cupy_failure_does_not_fall_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend_selection, "_resolve_cupy", lambda: (None, "test CUDA failure"))

    with pytest.raises(RuntimeError, match="CuPy backend unavailable: test CUDA failure"):
        resolve_backend("cupy")
