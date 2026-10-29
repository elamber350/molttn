import numpy as np
import pytest

pytest.importorskip("matplotlib")
pytestmark = pytest.mark.integration
from PIL import Image

from chain_mapping.spectral_densities import plotting as chain_plotting
from molecular_systems.bath_chains.plotting import _build_fock_metric_figure, _collect_fock_inputs
from molecular_systems.lvc.plotting import density_matrix, pulses, spectrum
from plot_style import load_matplotlib, save_figure


@pytest.mark.parametrize("kind", ["population", "pulse", "coherence", "fock_occ", "spectrum", "chain"])
def test_plot_entry_points_share_style(kind, tmp_path, monkeypatch):
    times = np.array([0.0, 1.0])
    measurements = {"a": np.ones(2), "b": np.ones(2), "ab": np.array([0.1j, 0.2j])}
    captured = []
    _, plt, _ = load_matplotlib()
    if kind == "population":
        monkeypatch.setattr(density_matrix, "save_figure", lambda fig, path: captured.append(fig))
        assert density_matrix.plot_populations(times, measurements, tmp_path / "population.png", labels=("a",), denominator_labels=("a", "b"), ylabel="Population")
        fig = captured[0]
    elif kind == "pulse":
        monkeypatch.setattr(pulses, "save_figure", lambda fig, path: captured.append(fig))
        pulses.plot_driving_pulse(times, times, times, tmp_path / "pulse.png")
        fig = captured[0]
    elif kind == "coherence":
        monkeypatch.setattr(density_matrix, "save_figure", lambda fig, path: captured.append(fig))
        assert density_matrix.plot_coherences(times, measurements, tmp_path / "coherence.png", columns=[[("a", "b")]])
        fig = captured[0]
    elif kind == "fock_occ":
        inputs = _collect_fock_inputs({"fock_occ_bath_D1_0": times}, ("D1",), fock_edge_offset=0)
        fig = _build_fock_metric_figure(times, plot_inputs=inputs, metric_key="fock_occ", panel_specs=[[("D1", "Site index")]], fock_edge_offset=0)
    elif kind == "spectrum":
        monkeypatch.setattr(spectrum, "save_figure", lambda fig, path: captured.append(fig))
        spectrum.plot_spectrum_and_dcf(times, np.exp(-times + 1j * times), tmp_path / "spectrum.png", half_range=0.1)
        fig = captured[0]
    else:
        # Exercise chain helpers with the same style used by AIE.
        _, plt, _ = load_matplotlib()
        fig, ax = plt.subplots()
        chain_plotting.plot_divided_sd(ax, times + 1, times + 1, "Density")
        chain_plotting._style_sd_axis(ax)
        ax.set_ylabel("Intensity")
        ax.legend()
    try:
        assert tuple(fig.get_size_inches()) == (22.5 if kind == "spectrum" else 7.5, 5.0)
        fig.canvas.draw()
        ax = fig.axes[0]
        x_label = fig._supxlabel if kind in {"coherence", "fock_occ"} else ax.xaxis.label
        ylabel = fig._supylabel if kind in {"coherence", "fock_occ"} else ax.yaxis.label
        assert x_label.get_fontsize() == ylabel.get_fontsize() == 16
        assert ylabel.get_fontproperties().get_name() == "cmr10"
        assert ax.lines[0].get_linewidth() == 1.2
        assert ax.get_xticklabels()[0].get_fontsize() == 12
        if ax.get_legend() is not None:
            assert ax.get_legend().get_texts()[0].get_fontsize() == 12
        if kind == "fock_occ":
            assert fig.axes[1].get_ylabel() == "Time (a.u.)"
            assert fig.axes[1].yaxis.label.get_fontsize() == 16
    finally:
        plt.close(fig)


@pytest.mark.parametrize("dpi", [75, 300], ids=["test", "production"])
def test_default_export_size_resolution_background_and_close(tmp_path, monkeypatch, dpi):
    if dpi == 300:
        monkeypatch.undo()  # Check production defaults without the test resolution override.
    _, plt, _ = load_matplotlib()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    path = tmp_path / "nested" / "plot.png"
    save_figure(fig, path)
    with Image.open(path) as saved:
        assert saved.size == (int(7.5 * dpi), int(5.0 * dpi))
        assert saved.info["dpi"] == pytest.approx((dpi, dpi), abs=0.01)
        assert saved.convert("RGBA").getpixel((0, 0)) == (255, 255, 255, 255)
    assert not plt.fignum_exists(fig.number)
