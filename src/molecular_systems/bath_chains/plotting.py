from collections.abc import Sequence
from pathlib import Path

import numpy as np

from plot_style import literal_label, load_matplotlib, make_colorbar_mapping, panel_figsize, plot_colored_series, save_figure, set_bilinear_site_axis, time_colorbar

from .layout import parse_bath_site
from .observables import fock_edge_label, parse_fock_edge_label, parse_fock_occ_label

FOCK_EDGE_FLOOR = 1e-16
FOCK_METRIC_SPECS = {"fock_occ": (0, "Total Occupation"), "fock_edge": (1, "Fock Edge Occupation"), "fock_dim": (2, "Current Fock Dimension")}

# Total occupation, Fock edge occupation, current Fock dimension; each array has shape (times, sites).
# Example: (fock_occ_matrix, fock_edge_matrix, fock_dim_matrix)
FockMetricMatrices = tuple[np.ndarray, np.ndarray, np.ndarray]

# Sorted site indices and metric matrices.
FockPlotInput = tuple[np.ndarray, FockMetricMatrices]


def _fock_edge_offset(measurements: dict[str, np.ndarray]) -> int:
    return next((parsed[0] for label in measurements if (parsed := parse_fock_edge_label(label)) is not None), 0)


def _collect_fock_inputs(measurements: dict[str, np.ndarray], anchors: Sequence[str], *, fock_edge_offset: int) -> dict[str, FockPlotInput]:
    plot_inputs: dict[str, FockPlotInput] = {}

    for anchor in anchors:
        metric_series_by_site_idx: dict[int, FockMetricMatrices] = {}
        for label, vals in measurements.items():
            site = parse_fock_occ_label(label)
            parsed = None if site is None else parse_bath_site(site)
            if parsed is None or parsed[0] != anchor:
                continue
            site_idx = parsed[1]
            fock_occs = np.maximum(np.real(np.asarray(vals, dtype=np.complex128)), 0.0)
            fock_edge_occ = np.real(np.asarray(measurements.get(fock_edge_label(site, fock_edge_offset=fock_edge_offset), np.full(fock_occs.shape, np.nan)))).astype(np.float64, copy=False)
            fock_dim = np.real(np.asarray(measurements.get(f"phys_dim_{site}", np.full(fock_occs.shape, np.nan)))).astype(np.float64, copy=False)
            metric_series_by_site_idx[site_idx] = (fock_occs, np.maximum(fock_edge_occ, FOCK_EDGE_FLOOR), fock_dim)

        if not metric_series_by_site_idx:
            continue

        sites = np.asarray(sorted(metric_series_by_site_idx), dtype=int)
        metric_series = tuple(np.column_stack([metric_series_by_site_idx[site][metric_idx] for site in sites]) for metric_idx in range(3))
        plot_inputs[anchor] = (sites, metric_series)
    return plot_inputs


def _build_fock_metric_figure(
    times: np.ndarray,
    *,
    plot_inputs: dict[str, FockPlotInput],
    metric_key: str,
    panel_specs: Sequence[Sequence[tuple[str, str]]],
    shared_colorbar: bool = False,
    bilinear_site_axis: bool = False,
    panel_titles: dict[str, str] | None = None,
    grid: bool = False,
    figsize: tuple[float, float] | None = None,
    fock_edge_offset: int,
):
    if metric_key not in FOCK_METRIC_SPECS:
        raise ValueError(f"invalid bath-site metric supplied, got {metric_key!r}")

    matplotlib, plt, _ = load_matplotlib()
    mappable = make_colorbar_mapping(times)
    metric_idx, metric_y_label = FOCK_METRIC_SPECS[metric_key]
    if metric_key == "fock_edge":
        metric_y_label = f"Fock Edge Occupation ({fock_edge_offset} Below Top)"
    max_site = max((int(sites[-1]) for sites, _ in plot_inputs.values() if sites.size), default=0)
    n_rows = len(panel_specs)
    n_columns = len(panel_specs[0])
    fig, axes = plt.subplots(n_rows, n_columns, figsize=figsize or panel_figsize(n_rows, n_columns), sharex=True, sharey=True, squeeze=False, layout="constrained")

    fig.supxlabel(panel_specs[0][0][1])
    fig.supylabel(metric_y_label)
    for row_idx, panel_row in enumerate(panel_specs):
        for column_idx, (anchor, _) in enumerate(panel_row):
            ax = axes[row_idx, column_idx]
            ax.set_title(literal_label((panel_titles or {}).get(anchor, anchor)))
            if not bilinear_site_axis:
                ax.set_xscale("symlog", linthresh=1)
            if metric_key == "fock_edge":
                ax.set_yscale("log", nonpositive="clip")
                ax.set_ylim(FOCK_EDGE_FLOOR, 1.1)
            elif metric_key == "fock_dim":
                ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, min_n_ticks=1))
            plot_input = plot_inputs.get(anchor)
            if plot_input is not None:
                sites, metric_series = plot_input
                plot_colored_series(ax, sites, metric_series[metric_idx], mappable=mappable)
                if not shared_colorbar:
                    time_colorbar(fig, mappable, ax=ax, label="Time (a.u.)")
            if bilinear_site_axis:
                set_bilinear_site_axis(ax, max_site, split_site=9, split_fraction=0.4, early_ticks=(0, 5), tail_tick_count=4)
            ax.grid(grid)

        for ax in axes[row_idx, len(panel_row) :]:
            ax.set_visible(False)

    if shared_colorbar:
        time_colorbar(fig, mappable, ax=axes.ravel().tolist(), label="Time (a.u.)")
    return fig


def plot_fock_metrics(
    times: np.ndarray,
    measurements: dict[str, np.ndarray],
    output_dir: str | Path,
    *,
    panel_specs: Sequence[Sequence[tuple[str, str]]],
    output_specs: Sequence[tuple[str, str, str]],
    shared_colorbar: bool = False,
    bilinear_site_axis: bool = False,
    panel_titles: dict[str, str] | None = None,
    grid: bool = False,
    figsize: tuple[float, float] | None = None,
) -> dict[str, Path]:
    """Write one grid plot per requested bath-site metric.

    Args:
        times: Time samples.
        measurements: Measurement series using fock_occ_bath_<anchor>_<idx> labels.
        output_dir: Destination directory.
        panel_specs: Rows of (anchor, x-axis label) panels.
        shared_colorbar: Use one time colorbar for the grid.
        bilinear_site_axis: Place sites 0–9 in the first 40% of the x-axis.
        panel_titles: Optional axis titles keyed by anchor.
        grid: Draw a light grid on each panel.
        figsize: Optional figure size in inches.

    Returns:
        Written image paths, or an empty mapping when no inputs are complete.
    """
    anchors = tuple(anchor for row in panel_specs for anchor, _ in row)
    fock_edge_offset = _fock_edge_offset(measurements)
    plot_inputs = _collect_fock_inputs(measurements, anchors, fock_edge_offset=fock_edge_offset)
    if not plot_inputs:
        return {}

    resolved_output_dir = Path(output_dir)
    output_paths: dict[str, Path] = {}
    for output_key, filename, metric_key in output_specs:
        output_path = resolved_output_dir / filename
        fig = _build_fock_metric_figure(
            times,
            plot_inputs=plot_inputs,
            metric_key=metric_key,
            panel_specs=panel_specs,
            shared_colorbar=shared_colorbar,
            bilinear_site_axis=bilinear_site_axis,
            panel_titles=panel_titles,
            grid=grid,
            figsize=figsize,
            fock_edge_offset=fock_edge_offset,
        )
        save_figure(fig, output_path)
        output_paths[output_key] = output_path
    return output_paths


__all__ = ["plot_fock_metrics"]
