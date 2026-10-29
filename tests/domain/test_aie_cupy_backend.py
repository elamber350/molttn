from __future__ import annotations

from pathlib import Path

import pytest

_CUPY_SKIP_REASON: str | None = None
try:
    import cupy

    if int(cupy.cuda.runtime.getDeviceCount()) < 1:
        _CUPY_SKIP_REASON = "No CUDA device is available."
except Exception as exc:
    _CUPY_SKIP_REASON = f"CuPy/CUDA unavailable: {exc}"

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(_CUPY_SKIP_REASON is not None, reason=_CUPY_SKIP_REASON or "CuPy unavailable"),
]

from _system_helpers import NO_GROWTH, methylene_blue_config, real_time, write_methylene_blue_coeffs

from molecular_systems import run_lvc_aie
from treetn.backend import is_cupy_array


def test_cupy_methylene_blue_workflow_smoke(tmp_path: Path) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    system, ttn_config = methylene_blue_config()
    workflow = run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH, bath_path=coeff_path, temp_K=0.0, evolve_times_by_mode=real_time(), backend="cupy"
    )

    assert "absorption" in workflow
    assert is_cupy_array(workflow["absorption"].evolution.latest_tns.site_tensors["system"])
