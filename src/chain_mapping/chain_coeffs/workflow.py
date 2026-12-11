from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..shared.constants import HARTREE_TO_CM1, SD_MATRIX_RTOL
from ..shared.validation import normalize_correlation_blocks, normalize_freq_windows, normalize_gauge, validate
from ..spectral_densities.core import SDMatrix, therm_freqs
from ..spectral_densities.diagnostics import print_reorg_diagnostics
from ..spectral_densities.io import save_sd_mat
from .coefficients import Bath
from .correlated import build_correlated_chains, factor_sd_matrix
from .io import save_bath


@dataclass(frozen=True, kw_only=True)
class BathConfig:
    """Bath-generation settings.

    'therm_freq_window_cm1_by_coord' is a required dict of coordinates to (min, max) pairs.
    Omitted coordinates keep every frequency.
    A cross SD is kept where both windows overlap.
    """

    temp_K: float
    n_coeffs: int | Mapping[str, int] = 600
    therm_freq_window_cm1_by_coord: dict[str, tuple[float | None, float | None]]
    gauge: str = "cholesky"
    rtol: float = SD_MATRIX_RTOL

    def __post_init__(self) -> None:
        lengths = self.n_coeffs
        if isinstance(lengths, Mapping):
            lengths = {coord: validate(length, dtype=int, ge=1, name=f"n_coeffs[{coord}]") for coord, length in lengths.items()}
        else:
            lengths = validate(lengths, dtype=int, ge=1, name="n_coeffs")
        object.__setattr__(self, "n_coeffs", lengths)
        object.__setattr__(self, "temp_K", validate(self.temp_K, ge=0, name="temp_K"))
        object.__setattr__(self, "gauge", normalize_gauge(self.gauge))
        object.__setattr__(self, "rtol", validate(self.rtol, ge=0, name="rtol"))
        object.__setattr__(self, "therm_freq_window_cm1_by_coord", normalize_freq_windows(self.therm_freq_window_cm1_by_coord))

    def window_cm1(self, coord: str) -> tuple[float, float]:
        """Return the resolved (min, max) window of one coordinate in cm^-1."""
        low, high = self.therm_freq_window_cm1_by_coord.get(coord, (None, None))
        return -np.inf if low is None else low, np.inf if high is None else high


def correlation_mask(coords: Sequence[str], correlation_blocks: tuple[tuple[str, ...], ...] | None) -> np.ndarray:
    """Return the allowed auto/cross correlations in coordinate order; no blocks allows all."""
    allowed = np.zeros((len(coords), len(coords)), dtype=bool)
    index = {coord: i for i, coord in enumerate(coords)}
    for block in normalize_correlation_blocks(coords, correlation_blocks):
        idx = [index[coord] for coord in block]
        allowed[np.ix_(idx, idx)] = True
    return allowed


def windowed_therm_sds(sd_mat: SDMatrix, config: BathConfig, blocks: tuple[tuple[str, ...], ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return thermal frequencies, their quadrature weights and the correlation-projected thermal SDs before and after windowing."""
    if len(sd_mat.freqs) < 2:
        raise ValueError("Trapezoidal quadrature requires at least two frequencies.")
    gaps = np.diff(sd_mat.freqs)
    trapezoid_weights = (np.concatenate((gaps, [0.0])) + np.concatenate(([0.0], gaps))) / 2
    correlation_masked_sds = sd_mat.vals * correlation_mask(sd_mat.coords, blocks)[:, :, None]
    freqs, source_indices, factor = therm_freqs(sd_mat.freqs, config.temp_K)
    full_therm_sds = correlation_masked_sds[:, :, source_indices] * factor
    freq_weights = trapezoid_weights[source_indices]
    # Zero-frequency becomes interior for the thermofield grid
    freq_weights[freqs == 0] = 2 * trapezoid_weights[0]
    bounds = np.array([config.window_cm1(coord) for coord in sd_mat.coords]) / HARTREE_TO_CM1
    inside = (freqs >= bounds[:, 0, None]) & (freqs <= bounds[:, 1, None])
    return freqs, freq_weights, full_therm_sds, full_therm_sds * (inside[:, None, :] & inside[None, :, :])


def generate_bath(
    sd_mat: SDMatrix,
    config: BathConfig,
    *,
    correlation_blocks: tuple[tuple[str, ...], ...] | None = None,
    output_dir: str | Path | None = "output",
    overwrite: bool = True,
    plot: bool = True,
    export_sds: bool = False,
    extra_metadata: Mapping[str, Any] | None = None,
) -> Bath:
    """Generate, save and return a Bath, with plots and optional SD exports.

    'output_dir' (default: 'output') holds 'bath.hdf5', 'sd_plot.png',
    'chain_params.png' and, when 'export_sds' is enabled, 'sd_mat.h5':
    the full, unthermalized input SD matrix, with coordinates and metadata.
    Outputs are overwritten by default; 'overwrite=False' protects 'bath.hdf5'.
    'plot=False' skips plots.
    'output_dir=None' returns the Bath without writing files/plots.
    'extra_metadata' (JSON-serializable) is added to the bath metadata, e.g. the chain sizing a Cholesky order was optimized for.
    """
    coords = sd_mat.coords
    blocks = normalize_correlation_blocks(coords, correlation_blocks)
    n_coeffs = config.n_coeffs
    named = set(config.therm_freq_window_cm1_by_coord)
    if isinstance(n_coeffs, Mapping):
        named |= set(n_coeffs)
    if not named <= set(coords):
        raise ValueError(f"Unknown coordinates in the chain configuration: {sorted(named - set(coords))}.")
    coord_indices = {coord: i for i, coord in enumerate(coords)}
    freqs, freq_weights, full_therm_sds, therm_sds = windowed_therm_sds(sd_mat, config, blocks)
    windows = {coord: config.window_cm1(coord) for coord in coords}

    factors = np.zeros_like(therm_sds)
    for block in blocks:
        idx = np.array([coord_indices[coord] for coord in block])
        factors[idx[:, None], idx] = factor_sd_matrix(therm_sds[idx[:, None], idx], gauge=config.gauge, rtol=config.rtol)
    chains = build_correlated_chains(freqs, factors, freq_weights, coords, n_coeffs=n_coeffs, temp_K=config.temp_K, gauge=config.gauge)

    try:
        print_reorg_diagnostics(sd_mat, freqs=freqs, full_therm_sds=full_therm_sds, windows=windows, temp_K=config.temp_K)
    except Exception as exc:
        # Reporting failures don't discard successfully mapped chains
        print(f"Warning: failed to compute reorganization diagnostics: {exc}")
    metadata = {
        "freq_min": float(sd_mat.freqs[sd_mat.freqs > 0][0]),
        "freq_max": float(sd_mat.freqs[-1]),
        "factor_rtol": config.rtol,
        "correlation_projection_max": float(np.max(np.abs(sd_mat.vals * ~correlation_mask(coords, blocks)[:, :, None]))),
        "factor_residual_max": float(np.max(np.abs(therm_sds - np.pi * np.einsum("ikf,jkf->ijf", factors, factors)))),
        "factor_order": [coord for block in blocks for coord in block],
        "requested_n_coeffs": dict(n_coeffs) if isinstance(n_coeffs, Mapping) else n_coeffs,
        "freq_windows_cm1": {coord: [float(bound) if np.isfinite(bound) else None for bound in window] for coord, window in windows.items()},
        "sd_metadata": sd_mat.metadata,
    }
    if clash := set(extra_metadata or {}) & set(metadata):
        raise ValueError(f"extra_metadata keys {sorted(clash)} are already set by generate_bath.")
    metadata.update(extra_metadata or {})
    bath = Bath(chains, metadata=metadata, correlation_blocks=blocks)
    if output_dir is None:
        return bath
    output_dir = Path(output_dir)
    save_bath(bath, output_dir / "bath.hdf5", overwrite=overwrite)
    if export_sds:
        save_sd_mat(sd_mat, output_dir / "sd_mat.h5", overwrite=True)
    if plot:
        from ..spectral_densities.plotting import plot_sds
        from .plotting import plot_chain_params

        plot_sds(sd_mat, temp_K=config.temp_K, freqs=freqs, therm_sds=therm_sds, windows=windows, output_path=output_dir / "sd_plot.png")
        plot_chain_params(bath, coords=sd_mat.coords, freqs=freqs, therm_sds=therm_sds, output_path=output_dir / "chain_params.png")
    return bath
