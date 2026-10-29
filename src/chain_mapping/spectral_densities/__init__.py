from importlib import import_module

EXPORTS = {
    "SD": ".core",
    "SDMatrix": ".core",
    "bose_occupation": ".core",
    "load_sd_mat": ".io",
    "plot_sds": ".plotting",
    "save_sd_mat": ".io",
    "therm_freqs": ".core",
}

__all__ = sorted(EXPORTS)


def __getattr__(name: str):
    """Import and cache a public symbol only when it is first requested."""
    if name not in EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
