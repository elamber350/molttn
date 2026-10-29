from __future__ import annotations

import inspect

from molecular_systems import run_lvc_aie


def test_aie_entrypoints_default_to_auto() -> None:
    for runner in (run_lvc_aie,):
        params = inspect.signature(runner).parameters
        assert params["backend"].default == "auto"
        assert all(params[name].default is inspect.Parameter.empty for name in ("chain_growth", "fock_growth"))
        assert "evolve_times_by_mode" in params
        assert "absorption_dt" not in params
        assert "absorption_final_time" not in params
