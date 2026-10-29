from importlib import import_module

EXPORTS = {"plot_aie_run": ".aie_run", "plot_spectrum_and_dcf": ".spectrum", "plot_driving_pulse": ".pulses"}
__all__ = sorted(EXPORTS)


def __getattr__(name: str):
    if name not in EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
