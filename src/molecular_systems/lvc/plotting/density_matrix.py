from collections.abc import Sequence
from pathlib import Path

import numpy as np

from plot_style import load_matplotlib, panel_figsize, plot_complex, save_figure

NORMALIZATION_FLOOR = 1e-14


def _masked_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Divide where the denominator exceeds the floor; NaN elsewhere."""
    fill = complex(np.nan, np.nan) if np.iscomplexobj(numerator) else np.nan
    normalized = np.full(numerator.shape, fill, dtype=numerator.dtype)
    np.divide(numerator, denominator, out=normalized, where=denominator > NORMALIZATION_FLOOR)
    return normalized


def _normalize_pop(pop_i: np.ndarray, total_pop: np.ndarray) -> np.ndarray:
    return _masked_divide(np.real(np.asarray(pop_i, dtype=np.complex128)), np.real(np.asarray(total_pop, dtype=np.complex128)))


def _normalize_coh(coh_ij: np.ndarray, pop_i: np.ndarray, pop_j: np.ndarray) -> np.ndarray:
    return _masked_divide(
        np.asarray(coh_ij, dtype=np.complex128), np.sqrt(np.maximum(np.real(np.asarray(pop_i, dtype=np.complex128)) * np.real(np.asarray(pop_j, dtype=np.complex128)), 0.0))
    )


def plot_populations(
    times: np.ndarray,
    measurements: dict[str, np.ndarray],
    output_path: str | Path,
    *,
    labels: Sequence[str],
    denominator_labels: Sequence[str],
    ylabel: str,
    title: str | None = None,
) -> bool:
    """Write normalized electronic populations when the required measurements exist."""

    required_labels = {*denominator_labels, *labels}
    if not all(label in measurements for label in required_labels):
        return False

    image_path = Path(output_path)
    _, plt, _ = load_matplotlib()
    times = np.asarray(times, dtype=np.float64)

    fig, ax = plt.subplots(figsize=panel_figsize(), layout="constrained")
    total_pop = sum(np.real(np.asarray(measurements[label], dtype=np.complex128)) for label in denominator_labels)
    for label in labels:
        vals = _normalize_pop(measurements[label], total_pop)
        ax.plot(times, vals, label=label)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    ax.legend(loc="upper right")

    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Time (a.u.)")
    ax.grid(True)
    save_figure(fig, image_path)
    return True


def plot_coherences(
    times: np.ndarray, measurements: dict[str, np.ndarray], output_path: str | Path, *, columns: Sequence[Sequence[tuple[str, str]]], column_titles: Sequence[str] = ()
) -> bool:
    """Write normalized coherences from population-key pairs, joining each pair for its measurement key."""

    if not all(label in measurements for pairs in columns for left, right in pairs for label in (left, right, left + right)):
        return False

    image_path = Path(output_path)
    _, plt, _ = load_matplotlib()
    times = np.asarray(times, dtype=np.float64)
    if not columns or not columns[0]:
        raise ValueError("coherence plot columns must be non-empty")

    n_rows = max(map(len, columns))
    fig, axes = plt.subplots(n_rows, len(columns), figsize=panel_figsize(n_rows, len(columns)), sharex=True, sharey=True, squeeze=False, layout="constrained")
    fig.supxlabel("Time (a.u.)")
    fig.supylabel("Normalized coherence")
    for column_idx, specs in enumerate(columns):
        for row_idx, (pop_i_label, pop_j_label) in enumerate(specs):
            coh_label = pop_i_label + pop_j_label
            coh = _normalize_coh(measurements[coh_label], measurements[pop_i_label], measurements[pop_j_label])
            ax = axes[row_idx, column_idx]
            plot_complex(ax, times, coh)
            ax.set_title(coh_label)
            ax.grid(True)
        if column_idx < len(column_titles):
            axes[0, column_idx].set_title(f"{column_titles[column_idx]}\n{axes[0, column_idx].get_title()}")
        for ax in axes[len(specs) :, column_idx]:
            ax.set_visible(False)
    axes[0, 0].legend(loc="upper right")
    save_figure(fig, image_path)
    return True


__all__ = ["plot_coherences", "plot_populations"]
