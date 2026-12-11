import pytest

import plot_style


@pytest.fixture(autouse=True)
def fast_plot_resolution(monkeypatch):
    monkeypatch.setitem(plot_style.PLOT_RC_PARAMS, "figure.dpi", 75)
    monkeypatch.setitem(plot_style.PLOT_RC_PARAMS, "savefig.dpi", 75)
    monkeypatch.setitem(plot_style.save_figure.__kwdefaults__, "dpi", 75)
    # Skip automatic per-checkpoint plotting inside run_lvc_aie; plotting smoke tests call plot_aie_run directly.
    monkeypatch.setattr("molecular_systems.lvc.workflow.plot_aie_run", lambda *args, **kwargs: {})
