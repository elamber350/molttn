from importlib import import_module

EXPORTS = {
    "ChainBranch": ".branch",
    "bosonic_number_diagonal": ".operators",
}

__all__ = sorted(EXPORTS)


def __getattr__(name: str):
    """Import and cache a public symbol only when it is first requested."""
    if name not in EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
