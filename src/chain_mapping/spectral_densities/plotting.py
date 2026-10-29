import numpy as np

from plot_style import load_matplotlib, panel_figsize, save_figure

from ..shared.constants import HARTREE_TO_CM1
from ..shared.validation import normalize_freq_windows, validate
from .core import SDMatrix, therm_freqs


def _style_sd_axis(ax, xlabel=True) -> None:
    """Apply shared frequency-axis styling to a spectral-density plot.

    Args:
        ax (matplotlib.axes.Axes): Axis to style.
        xlabel (bool, optional): Whether to add the lower x-axis label.
    """
    if xlabel:
        ax.set_xlabel(r"$\omega$ (cm$^{-1}$)")
    ax.tick_params(direction="in")
    secax = ax.secondary_xaxis("top", functions=(lambda x: x / HARTREE_TO_CM1, lambda x: x * HARTREE_TO_CM1))
    secax.set_xlabel(r"$\omega$ (Hartree)")
    secax.tick_params(direction="in")
    ax.grid(True)


def plot_divided_sd(ax, freqs, vals, label, **plot_kwargs) -> None:
    """Plot validated Hartree samples divided by π times absolute frequency."""
    nonzero = freqs != 0.0
    x = freqs[nonzero]
    with np.errstate(divide="ignore", invalid="ignore"):
        y_div = vals[nonzero] / (np.pi * np.abs(x))
    finite = np.isfinite(y_div)
    if np.any(finite):
        ax.plot(x[finite] * HARTREE_TO_CM1, y_div[finite], label=label, **plot_kwargs)


def _apply_symlog_intensity_axis(ax, matplotlib) -> None:
    """Give the linear -10..10 band 60% of the displayed height."""
    lower, upper = ax.get_ylim()
    lower, upper = min(lower, -10.0), max(upper, 11.0)
    # Matplotlib rescales linscale by 1 / (1 - 1 / base).
    log_span = np.log10(-lower / 10.0) + np.log10(upper / 10.0)
    ax.set_yscale("symlog", linthresh=10.0, linscale=1.5 * log_span / 2.0 * 0.9, base=10)
    ax.set_ylim(lower, upper)
    outer_ticks = 10.0 ** np.arange(1, int(np.ceil(np.log10(max(-lower, upper)))) + 1)
    outer_ticks = (outer_ticks[:, None] * [1.5, 2, 5, 10]).ravel()
    ticks = np.concatenate((-outer_ticks[::-1], [-10, -5, 0, 5, 10], outer_ticks))
    ax.set_yticks(ticks[(ticks >= lower) & (ticks <= upper)])
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.axhline(-10, color="0.5", linestyle=":", linewidth=0.8)
    ax.axhline(10, color="0.5", linestyle=":", linewidth=0.8)


def plot_sds(sd_mat: SDMatrix, *, temp_K: float, freqs=None, therm_sds=None, windows=None, output_path="sd_plot.png") -> None:
    """Write raw and thermalized windowed SDs and their nonzero crosses.

    Args:
        sd_mat: Unthermalized SD matrix in Hartree; its coordinate order labels both panels.
        temp_K: Temperature in Kelvin.
        freqs: Optional thermal frequency grid in Hartree, supplied together with therm_sds.
        therm_sds: Optional (coordinate, coordinate, frequency) thermalized spectral-density matrix, e.g. after correlation projection.
            With neither supplied, thermalize sd_mat directly without generating chains.
        windows: Optional coordinate-to-(min, max) bounds in cm^-1; None endpoints
            and omitted coordinates are unbounded. Bounds apply to the thermal axis.
        output_path (str or pathlib.Path, optional): Destination PNG path.
    """
    temp_K = validate(temp_K, ge=0, name="temp_K")
    coords = sd_mat.coords
    if (freqs is None) != (therm_sds is None):
        raise ValueError("freqs and therm_sds must be supplied together.")
    if freqs is None:
        freqs, source_indices, factor = therm_freqs(sd_mat.freqs, temp_K)
        therm_sds = sd_mat.vals[:, :, source_indices] * factor
    freqs = validate(freqs, ndim=1, copy=False, name="freqs")
    therm_sds = validate(therm_sds, ndim=3, copy=False, name="therm_sds")
    if not len(freqs) or therm_sds.shape != (len(coords), len(coords), len(freqs)):
        raise ValueError("Thermalized spectral-density matrix must have shape (coordinates, coordinates, freqs) on a nonempty one-dimensional grid.")
    if np.any(np.diff(freqs) <= 0):
        raise ValueError("Thermalized frequencies must be strictly increasing.")
    windows = normalize_freq_windows({} if windows is None else windows)
    if set(windows) - set(coords):
        raise ValueError("Frequency windows must use the SD coordinate labels.")
    windows = {coord: (-np.inf if low is None else low, np.inf if high is None else high) for coord, (low, high) in windows.items()}
    bounds = np.array([windows.get(coord, (-np.inf, np.inf)) for coord in coords]) / HARTREE_TO_CM1
    inside = (freqs >= bounds[:, 0, None]) & (freqs <= bounds[:, 1, None])
    raw_inside = (sd_mat.freqs >= bounds[:, 0, None]) & (sd_mat.freqs <= bounds[:, 1, None])
    pairs = [(i, j) for i in range(len(coords)) for j in range(i + 1, len(coords)) if np.any(therm_sds[i, j, inside[i] & inside[j]])]
    matplotlib, plt, _ = load_matplotlib()
    cmap = plt.get_cmap("tab20")
    colors = {coord: cmap(i % cmap.N) for i, coord in enumerate(coords)}
    active = freqs[inside.any(axis=0)]
    span = (active.min(), active.max()) if active.size else (freqs.min(), freqs.max())

    fig, axes = plt.subplots(1, 2, figsize=panel_figsize(1, 2), layout="constrained")
    panels = ((sd_mat.freqs, sd_mat.vals, raw_inside, "", "Unthermalized"), (freqs, therm_sds, inside, " thermal", "Thermalized"))
    for ax, (grid, vals, masks, suffix, title) in zip(axes, panels, strict=True):
        for i, coord in enumerate(coords):
            plot_divided_sd(ax, grid[masks[i]], vals[i, i, masks[i]], f"{coord}{suffix}", color=colors[coord])
        for count, (i, j) in enumerate(pairs):
            keep = masks[i] & masks[j]
            plot_divided_sd(ax, grid[keep], vals[i, j, keep], f"Cross{suffix}" if count == 0 else "_nolegend_", color="0.35", linestyle="-", alpha=0.5)
        ax.set_xlim(span[0] * HARTREE_TO_CM1, span[1] * HARTREE_TO_CM1)
        ax.set_title(title)
        _style_sd_axis(ax)
        _apply_symlog_intensity_axis(ax, matplotlib)
    axes[0].set_xlim(left=max(span[0], 0.0) * HARTREE_TO_CM1)
    axes[0].set_ylabel(r"Intensity / ($\pi |\omega|$)")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, legend_labels, ncols=min(len(legend_labels), 3))
    save_figure(fig, output_path)
