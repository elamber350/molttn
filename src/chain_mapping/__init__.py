from importlib import import_module

EXPORTS = {
    "ChainCoeffs": ".chain_coeffs.coefficients",
    "BathConfig": ".chain_coeffs.workflow",
    "Bath": ".chain_coeffs.coefficients",
    "SD": ".spectral_densities.core",
    "SDMatrix": ".spectral_densities.core",
    "generate_bath": ".chain_coeffs.workflow",
    "load_bath": ".chain_coeffs.io",
    "load_sd_mat": ".spectral_densities.io",
    "save_bath": ".chain_coeffs.io",
    "save_sd_mat": ".spectral_densities.io",
}

__all__ = sorted(EXPORTS)


def __getattr__(name: str):
    """Import and cache a public symbol only when it is first requested."""
    if name not in EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
