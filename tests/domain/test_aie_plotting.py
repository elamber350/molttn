from __future__ import annotations

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")

from plot_style import load_matplotlib, make_colorbar_mapping, plot_colored_series, rainbow_cmap, save_figure, set_bilinear_site_axis


@pytest.mark.parametrize("missing", [None, "energy", "norm"])
def test_run_energy_and_norm_plots_use_saved_measurements(tmp_path, monkeypatch, missing) -> None:
    from molecular_systems.lvc.molecules import METHYLENE_BLUE
    from molecular_systems.lvc.plotting import aie_run as plotting

    times = np.array([0.0, 0.5, 1.0])
    measurements = {"energy": np.array([-0.2, -0.3, -0.4]) + 1e-16j, "norm": np.array([np.sqrt(2.0), 1.4, 1.3])}
    measurements.update(D1=np.array([0.25, 0.15, 0.0]), D2=np.array([0.75, 0.35, 0.0]))
    if missing is not None:
        measurements.pop(missing)
    monkeypatch.setattr(plotting, "load_aie_measurements", lambda path: (times, measurements, {"energy_ref": 0.5}))
    monkeypatch.setattr(plotting, "_plot_schmidt", lambda *args: {})

    def check_and_save(fig, path):
        try:
            assert len(fig.axes) == 1
            ax = fig.axes[0]
            label = path.stem
            np.testing.assert_array_equal(ax.lines[0].get_xdata(), times)
            expected = np.array([8.1634158737964, -1.3605693122994, -10.8845544983952]) if label == "energy" else measurements["norm"]
            np.testing.assert_allclose(ax.lines[0].get_ydata(), expected)
            assert ax.get_xlabel() == "Time (a.u.)"
            assert ax.get_ylabel() == ("Energy (eV)" if label == "energy" else "Norm")
            assert ax.get_yscale() == "linear"
        finally:
            save_figure(fig, path)

    monkeypatch.setattr(plotting, "save_figure", check_and_save)
    paths = plotting.plot_aie_run(tmp_path / "run.h5", METHYLENE_BLUE, output_dir=tmp_path / "plots")
    for label in ("energy", "norm"):
        if missing is None:
            assert paths[f"{label}_png"] == tmp_path / "plots" / f"{label}.png"
            assert paths[f"{label}_png"].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        else:
            assert f"{label}_png" not in paths
            assert not (tmp_path / "plots" / f"{label}.png").exists()
    assert "energy_norm_png" not in paths
    assert not (tmp_path / "plots" / "energy_norm.png").exists()


def test_shared_plot_fonts_include_labels_ticks_titles_and_legend() -> None:
    with matplotlib.rc_context({"font.family": "sans-serif"}):
        _, plt, _ = load_matplotlib()
        fig, ax = plt.subplots()
        try:
            ax.set(xlabel="Site index", ylabel="Occupation", title="Bath")
            ax.plot([0, 1], [0, 1], label="State")
            legend = ax.legend()
            fig.canvas.draw()
            texts = [ax.xaxis.label, ax.yaxis.label, ax.title, *ax.get_xticklabels(), *ax.get_yticklabels(), *legend.get_texts()]
            assert all(text.get_fontproperties().get_name() == "cmr10" for text in texts)
        finally:
            plt.close(fig)


@pytest.mark.parametrize("max_site", [10, 14, 30, 100, 1000])
def test_bilinear_site_ticks_stay_sparse_in_display_space(max_site) -> None:
    _, plt, _ = load_matplotlib()
    fig, ax = plt.subplots(figsize=(4.4, 4))
    try:
        set_bilinear_site_axis(ax, max_site, split_site=9, split_fraction=0.4, early_ticks=(0, 5), tail_tick_count=4)
        ticks = ax.get_xticks()
        assert len(ticks) <= 6
        assert ticks[0] == 0
        assert ticks[-1] == max_site
        assert np.all(ticks == np.rint(ticks))
        positions = ax.transData.transform(np.column_stack((ticks, np.zeros_like(ticks))))[:, 0]
        assert np.all(np.diff(positions) > 0.1 * ax.bbox.width)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("max_site", [3, 20])
def test_bilinear_axis_uses_supplied_layout(max_site):
    _, plt, _ = load_matplotlib()
    fig, ax = plt.subplots()
    try:
        set_bilinear_site_axis(ax, max_site, split_site=4, split_fraction=0.6, early_ticks=(0, 2), tail_tick_count=3)
        if max_site <= 4:
            np.testing.assert_array_equal(ax.get_xticks(), np.arange(max_site + 1))
        else:
            np.testing.assert_array_equal(ax.get_xticks(), [0, 2, 4, 12, 20])
            transform = ax.xaxis.get_transform()
            np.testing.assert_allclose(transform.transform([0, 4, 20]), [0, 0.6, 1])
            np.testing.assert_allclose(transform.inverted().transform([0, 0.6, 1]), [0, 4, 20])
    finally:
        plt.close(fig)


def test_timeslices_leave_symlog_tick_spacing_to_locator() -> None:
    _, plt, _ = load_matplotlib()
    fig, ax = plt.subplots()
    try:
        ax.set_xscale("symlog", linthresh=1)
        locator = ax.xaxis.get_major_locator()
        plot_colored_series(ax, np.arange(30), np.ones((1, 30)), mappable=make_colorbar_mapping(np.array([0.0])))
        assert ax.xaxis.get_major_locator() is locator
    finally:
        plt.close(fig)


def test_rainbow_cmap_uses_shared_schmidt_color_stops() -> None:
    mcolors = matplotlib.colors
    cmap = rainbow_cmap(mcolors)

    assert cmap.name == "rainbow"
    for position, color_name in (
        (0.0, "white"),
        (0.1, "violet"),
        (0.2, "blue"),
        (0.4, "cyan"),
        (0.6, "green"),
        (0.8, "orange"),
        (1.0, "red"),
    ):
        np.testing.assert_allclose(cmap(position), mcolors.to_rgba(color_name), atol=1e-2)


def test_save_figure_closes_after_write_failure(tmp_path, monkeypatch) -> None:
    _, plt, _ = load_matplotlib()
    fig, _ = plt.subplots()

    def fail_save(*args, **kwargs):
        raise OSError("write failed")

    monkeypatch.setattr(fig, "savefig", fail_save)
    with pytest.raises(OSError, match="write failed"):
        save_figure(fig, tmp_path / "nested" / "plot.png")
    assert not plt.fignum_exists(fig.number)
