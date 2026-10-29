from importlib import import_module

EXPORTS = {
    "ChainCoeffs": ".coefficients",
    "BathConfig": ".workflow",
    "GAUGES": "..shared.constants",
    "Bath": ".coefficients",
    "build_chain": ".recurrence",
    "correlation_mask": ".workflow",
    "eigvals_to_jacobi": ".recurrence",
    "factor_sd_matrix": ".correlated",
    "generate_bath": ".workflow",
    "load_bath": ".io",
    "build_correlated_chains": ".correlated",
    "plot_chain_params": ".plotting",
    "save_bath": ".io",
}

__all__ = sorted(EXPORTS)


def __getattr__(name: str):
    """Import and cache a public symbol only when it is first requested."""
    if name not in EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
