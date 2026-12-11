from importlib import import_module

from .lvc import EXPORTS as _LVC_EXPORTS

EXPORTS = {
    "ChainGrowth": ".bath_chains.adaptive",
    "FockGrowth": ".bath_chains.adaptive",
    "best_cholesky_blocks": ".bath_chains.ordering",
    **{name: f".lvc{module}" for name, module in _LVC_EXPORTS.items()},
}

__all__ = sorted(EXPORTS)


def __getattr__(name: str):
    """Import and cache a public symbol only when it is first requested."""
    if name not in EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
