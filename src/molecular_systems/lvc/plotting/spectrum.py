from pathlib import Path

import numpy as np

from plot_style import load_matplotlib, panel_figsize, plot_complex, save_figure

N_SPECTRUM_POINTS = 5000


def compute_continuous_ft(times: np.ndarray, signal: np.ndarray, energies: np.ndarray) -> np.ndarray:
    """Compute continuous FT via trapezoidal rule. Supports uneven timesteps. O(N^2) complexity.

    Args:
        times: Times at which signal is sampled.
        signal: Complex signal(s) at sampled times. Expected shape: (n_signals, len(times)).
        energies: Energy grid over which FT is desired.

    Returns:
        Complex transform(s). Shape: (n_signals, len(energies))
    """
    times = np.asarray(times, dtype=float)
    signal = np.asarray(signal, dtype=np.complex128)
    energies = np.asarray(energies, dtype=float)
    spectrum = np.zeros((*signal.shape[:-1], energies.size), dtype=np.complex128)

    half_gaps = np.diff(times) / 2
    quadrature_weights = np.zeros_like(times)
    quadrature_weights[:-1] += half_gaps
    quadrature_weights[1:] += half_gaps

    # Batch energies while limiting the phase/kernel arrays to a few MiB.
    batch_size = max(1, 262_144 // max(times.size, 1))
    for start in range(0, energies.size, batch_size):
        stop = start + batch_size
        spectrum[..., start:stop] = np.einsum("ij,...j->...i", np.exp(1j * energies[start:stop, None] * times), signal * quadrature_weights)
    return spectrum


def compute_spectrum(
    times: np.ndarray, dcf: np.ndarray, *, half_range: float, state_resolved_dcfs: dict[str, np.ndarray] | None = None, energy_ref: float = 0.0
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Compute a centered DCF spectrum and optional state-resolved spectra.

    Args:
        times: Time grid in atomic units.
        dcf: Complex DCF.
        half_range: Half-width of the energy grid around 'energy_ref' in atomic units.
        state_resolved_dcfs: Optional correlation functions keyed by model state name.
        energy_ref: Reference energy in atomic units used to center the spectrum.

    Returns:
        Energy grid in atomic units, real FT, and dict mapping state labels to Re FTs (empty if no states supplied).
    """
    energies = np.linspace(energy_ref - half_range, energy_ref + half_range, N_SPECTRUM_POINTS)
    state_resolved_dcfs = state_resolved_dcfs or {}
    dcfs = np.stack((np.asarray(dcf, dtype=np.complex128), *state_resolved_dcfs.values()))
    re_fts = compute_continuous_ft(times, dcfs, energies).real
    return energies, re_fts[0], {str(label): vals for label, vals in zip(state_resolved_dcfs, re_fts[1:], strict=True)}


def plot_spectrum_and_dcf(
    times: np.ndarray,
    dcf: np.ndarray,
    output_path: Path,
    *,
    half_range: float,
    state_resolved_dcfs: dict[str, np.ndarray] | None = None,
    energy_ref: float = 0.0,
    energy_conversion_factor: float | None = None,
    energy_unit: str | None = None,
    energy_lims: tuple[float | None, float | None] | None = None,
) -> None:
    """Compute and write a spectrum and correlation-function diagnostic figure.

    Args:
        times: Time grid in au.
        dcf: Complex DCF.
        output_path: Destination image path.
        half_range: Half-width of the energy grid around 'energy_ref' in au.
        state_resolved_dcfs: Optional dict mapping state name to DCF component.
        energy_ref: Reference energy in au (centers spectrum).
        energy_conversion_factor: Optional multiplier for displayed energies; None leaves them unchanged.
        energy_unit: Unit label for the energy axis.
        energy_lims: Optional lower and upper limits in 'energy_unit'.
    """
    energies, re_ft_dcf, state_resolved_re_ft_dcfs = compute_spectrum(times, dcf, half_range=half_range, state_resolved_dcfs=state_resolved_dcfs, energy_ref=energy_ref)
    _, plt, _ = load_matplotlib()
    abs_dcf = np.abs(dcf)
    factor = 1.0 if energy_conversion_factor is None else energy_conversion_factor
    display_energies = np.asarray(energies, dtype=float) * factor

    fig, (ax_spectrum, ax_dcf, ax_decay) = plt.subplots(1, 3, figsize=panel_figsize(1, 3), layout="constrained")

    ax_spectrum.plot(display_energies, re_ft_dcf, label="Total")
    if state_resolved_re_ft_dcfs:
        for label, vals in state_resolved_re_ft_dcfs.items():
            ax_spectrum.plot(display_energies, vals, label=label)
        ax_spectrum.legend(loc="best")
    ax_spectrum.set(xlabel="Energy" if energy_unit is None else f"Energy ({energy_unit})", ylabel="Re FT DCF")
    ax_spectrum.grid(True)
    ax_spectrum.set_xlim(display_energies[[0, -1]] if energy_lims is None else energy_lims)

    times = np.asarray(times, dtype=float)

    plot_complex(ax_dcf, times, dcf)
    ax_dcf.set(xlabel="Time (a.u.)", ylabel="DCF")
    ax_dcf.grid(True)
    ax_dcf.legend(loc="best")

    ax_decay.plot(times, abs_dcf / abs_dcf[0])
    ax_decay.set_yscale("log")
    ax_decay.set(xlabel="Time (a.u.)", ylabel="Abs DCF / Abs DCF(0)")
    ax_decay.grid(True)

    save_figure(fig, output_path)


__all__ = ["compute_continuous_ft", "compute_spectrum", "plot_spectrum_and_dcf"]
