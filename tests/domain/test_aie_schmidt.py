from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
pytest.importorskip("matplotlib")

from _system_helpers import D1, D2, C

from molecular_systems.lvc.plotting import aie_run as plotting
from molecular_systems.lvc.plotting.aie_run import SCHMIDT_COEFFS_SQ_FLOOR
from plot_style import literal_label, load_matplotlib, rainbow_cmap


def _write_schmidt_h5(path: Path, *, series_by_site: dict[str, np.ndarray], times) -> None:
    with h5py.File(path, "w") as h5_file:
        data = h5_file.create_group("evolution").create_group("data")
        data.create_dataset("schmidt_times", data=np.asarray(times, dtype=np.float64))
        group = data.create_group("schmidt_coeffs")
        for site, series in series_by_site.items():
            group.create_dataset(site, data=np.asarray(series, dtype=np.float64))


def _captured_figures(monkeypatch, tmp_path, series_by_site, times, anchors):
    figures = {}
    monkeypatch.setattr(plotting, "save_figure", lambda fig, path: figures.__setitem__(Path(path).name, fig))
    h5_path = tmp_path / "absorption.h5"
    _write_schmidt_h5(h5_path, series_by_site=series_by_site, times=times)
    paths = plotting._plot_schmidt(h5_path, tmp_path, anchors)
    return paths, figures


def test_chain_schmidt_figure_has_one_panel_per_chain_and_one_colorbar(monkeypatch, tmp_path) -> None:
    series = {
        f"{D1}_1": np.array([[0.5, 0.2, 0.05], [0.4, 0.15, 0.04]]),
        f"{D1}_0": np.array([[0.6, 0.06], [0.5, 0.05]]),
        f"{D2}_0": np.array([[0.45, 0.045], [0.35, 0.035]]),
        f"{C}_0": np.array([[0.35, 0.035], [0.25, 0.025]]),
        "router_tuning": np.array([[0.9, 0.1], [0.8, 0.2]]),
    }
    paths, figures = _captured_figures(monkeypatch, tmp_path, series, [1.0, 2.0], ("D1", "D2", "D1_D2"))
    _, plt, _ = load_matplotlib()
    try:
        assert set(paths) == {"schmidt_png", "router_schmidt_png"}
        fig = figures["schmidt.png"]
        plot_axes = fig.axes[:3]
        assert all(ax.get_subplotspec().get_gridspec().get_geometry() == (1, 3) for ax in plot_axes)
        assert [ax.get_title() for ax in plot_axes] == [literal_label(label) for label in ("D1", "D2", "D1_D2")]
        assert fig.axes[3].get_ylabel() == "Time (a.u.)"
        assert fig._supxlabel.get_text() == "Site index"
        assert fig._supylabel.get_text() == r"$\chi\sigma_{\min}^2$"
        assert all(ax.get_xlabel() == ax.get_ylabel() == "" for ax in plot_axes)
        assert all(ax.get_shared_x_axes().joined(ax, plot_axes[0]) for ax in plot_axes)
        assert all(ax.get_shared_y_axes().joined(ax, plot_axes[0]) for ax in plot_axes)
        assert all(ax.get_yscale() == "log" and len(ax.lines) == 2 for ax in plot_axes)
        np.testing.assert_array_equal(plot_axes[0].lines[0].get_xdata(), [0, 1])
        np.testing.assert_allclose(plot_axes[0].lines[0].get_ydata(), [2 * 0.06**2, 3 * 0.05**2])
        assert len(figures["router_schmidt.png"].axes[0].lines) == 1
    finally:
        for fig in figures.values():
            plt.close(fig)


def test_single_schmidt_timeslice_uses_red_and_clips_invalid_schmidt_coeffs_sq(monkeypatch, tmp_path) -> None:
    series = {f"{D1}_1": np.array([[1.0, 0.0]]), f"{D1}_4": np.array([[1.0, np.nan]]), f"{D1}_7": np.array([[1.0, 1e-8]])}
    _, figures = _captured_figures(monkeypatch, tmp_path, series, [3.0], ("D1",))
    _, plt, mcolors = load_matplotlib()
    try:
        line = figures["schmidt.png"].axes[0].lines[0]
        np.testing.assert_array_equal(line.get_xdata(), [1, 4, 7])
        np.testing.assert_allclose(line.get_ydata(), [SCHMIDT_COEFFS_SQ_FLOOR] * 3)
        np.testing.assert_allclose(line.get_color(), rainbow_cmap(mcolors)(1.0))
    finally:
        for fig in figures.values():
            plt.close(fig)


def test_empty_schmidt_record_writes_nothing(tmp_path) -> None:
    h5_path = tmp_path / "absorption.h5"
    _write_schmidt_h5(h5_path, series_by_site={}, times=[])
    assert plotting._plot_schmidt(h5_path, tmp_path, ("D1",)) == {}
