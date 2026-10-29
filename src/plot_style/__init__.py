from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from matplotlib.cm import ScalarMappable

PANEL_SIZE = (7.5, 5.0)
PLOT_DPI = 300
SERIES_COLORS = ("blue", "red", "black", "green", "cyan", "magenta", "orange")
PLOT_RC_PARAMS = {
    "font.family": "cmr10",
    "font.serif": ["cmr10"],
    "font.size": 12.0,
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.formatter.limits": (-3, 4),
    "axes.unicode_minus": False,
    "axes.labelsize": 16.0,
    "axes.titlesize": 16.0,
    "axes.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.grid": True,
    "axes.grid.which": "major",
    "xtick.labelsize": 12.0,
    "ytick.labelsize": 12.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 4.0,
    "ytick.major.size": 4.0,
    "xtick.minor.size": 2.0,
    "ytick.minor.size": 2.0,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "legend.fontsize": 12.0,
    "legend.frameon": False,
    "legend.borderpad": 0.4,
    "legend.labelspacing": 0.5,
    "lines.linewidth": 1.2,
    "lines.markersize": 6.0,
    "grid.color": "0.5",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.2,
    "figure.figsize": PANEL_SIZE,
    "figure.labelsize": 16.0,
    "figure.constrained_layout.use": True,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.transparent": False,
    "savefig.dpi": PLOT_DPI,
}


def panel_figsize(rows: int = 1, columns: int = 1) -> tuple[float, float]:
    return PANEL_SIZE[0] * columns, PANEL_SIZE[1] * rows


def literal_label(label: str) -> str:
    return label if "$" in label else label.replace("_", r"$\_$")


def load_matplotlib() -> tuple[Any, Any, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    from cycler import cycler

    matplotlib.rcParams.update(PLOT_RC_PARAMS)
    matplotlib.rcParams["axes.prop_cycle"] = cycler(color=SERIES_COLORS)
    return matplotlib, plt, mcolors


def save_figure(fig, output_path: str | Path, *, dpi: int | None = PLOT_DPI) -> None:
    import matplotlib.pyplot as plt

    try:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi, facecolor="white", transparent=False)
    finally:
        plt.close(fig)


def rainbow_cmap(mcolors: Any) -> Any:
    return mcolors.LinearSegmentedColormap.from_list("rainbow", ((0.0, "white"), (0.1, "violet"), (0.2, "blue"), (0.4, "cyan"), (0.6, "green"), (0.8, "orange"), (1.0, "red")))


def make_colorbar_mapping(y: np.ndarray):
    matplotlib, _, mcolors = load_matplotlib()
    y = np.asarray(y, dtype=float)
    cmap = rainbow_cmap(mcolors)
    if y.size == 1:
        cmap = mcolors.ListedColormap((cmap(1.0),))
        norm = mcolors.Normalize(vmin=y[0] - 0.5, vmax=y[0] + 0.5)
    else:
        norm = mcolors.Normalize(vmin=y[0], vmax=y[-1])
    mappable = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array(y)
    return mappable


def time_colorbar(fig, mappable, *, ax, label: str):
    """Give shared and individual time colourbars the same width and labels."""
    bar = fig.colorbar(mappable, ax=ax, label=label, fraction=0.045, pad=0.03, aspect=25)
    times = mappable.get_array()
    if times.size == 1:
        bar.set_ticks(times)
    return bar


def set_bilinear_site_axis(ax, max_site: int, *, split_site: int, split_fraction: float, early_ticks: Sequence[int], tail_tick_count: int) -> None:
    """Use two linear segments with caller-supplied split and tick settings."""
    if split_site <= 0 or not 0 < split_fraction < 1:
        raise ValueError("split_site must be positive and split_fraction must be between zero and one.")
    if tail_tick_count < 2:
        raise ValueError("tail_tick_count must be at least two.")
    if max_site <= split_site:
        ax.set_xlim(0, max(1, max_site))
        ax.set_xticks(range(max_site + 1))
        return

    first_slope = split_fraction / split_site
    later_slope = (1 - split_fraction) / (max_site - split_site)

    def forward(x):
        x = np.asarray(x)
        return np.where(x <= split_site, first_slope * x, split_fraction + later_slope * (x - split_site))

    def inverse(x):
        x = np.asarray(x)
        return np.where(x <= split_fraction, x / first_slope, split_site + (x - split_fraction) / later_slope)

    ax.set_xscale("function", functions=(forward, inverse))
    ax.set_xlim(0, max_site)
    ticks = np.unique(np.concatenate((early_ticks, np.rint(np.linspace(split_site, max_site, tail_tick_count)).astype(int))))
    ax.set_xticks(ticks)


def plot_colored_series(ax, x: np.ndarray, y: np.ndarray, *, mappable: "ScalarMappable") -> None:
    """Draw one curve per sample using the supplied color mapping."""
    times = mappable.get_array()
    for row, color in zip(y, mappable.to_rgba(times), strict=True):
        ax.plot(x, row, color=color, alpha=0.3)
    if ax.get_xscale() == "linear" and len(x) <= 30:
        ax.set_xticks(x, [str(val) for val in x])


def plot_complex(ax, x: np.ndarray, y: np.ndarray, *, labels: Sequence[str] = ("Re", "Im", "Abs")) -> None:
    for transform, label in zip((np.real, np.imag, np.abs), labels, strict=True):
        ax.plot(x, transform(y), label=label)
