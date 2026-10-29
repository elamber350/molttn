"""LVC model -> tree network -> AIE run -> results.

1. system, layout, config, molecules: electronic states, router tree, tree dimensions and the molecule catalog.
2. network: resolve_network, then the TNO, TNS, observable, bond-dimension and pulse-block builders.
3. pulses, inputs, workflow: run_lvc_aie builds the shared AIEInputs once, then propagates each mode.
4. results, plotting: run results, their HDF5 files and the plots made from them.
"""

from importlib import import_module

EXPORTS = {
    "AIEResumeData": ".results",
    "AIERunResult": ".results",
    "ElectronicSystem": ".system",
    "GaussianPulse": ".pulses",
    "RouterLayout": ".layout",
    "ChiProfile": ".config",
    "TTNConfig": ".config",
    "LVCNetwork": ".network",
    "build_initial_tns": ".network",
    "build_tno": ".network",
    "resolve_network": ".network",
    "load_aie_resume_data": ".results",
    "save_aie_outputs": ".results",
    "plot_aie_run": ".plotting",
    "run_lvc_aie": ".workflow",
}

__all__ = sorted(EXPORTS)


def __getattr__(name: str):
    """Import and cache a public symbol only when it is first requested."""
    if name not in EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
