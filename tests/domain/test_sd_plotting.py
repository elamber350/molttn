import numpy as np
import pytest

from chain_mapping.shared.constants import HARTREE_TO_CM1
from chain_mapping.spectral_densities import SD, SDMatrix, load_sd_mat, plotting, save_sd_mat
from plot_style import load_matplotlib

pytestmark = pytest.mark.integration


@pytest.fixture
def sd_mat():
    freqs = np.array([0.0, 0.001, 0.002, 0.003])
    vals = np.array([[2.0, -0.5], [-0.5, 1.0]])[:, :, None] * freqs
    return SDMatrix(freqs, vals, ("first", "second"))


@pytest.mark.parametrize("temp_K", [0.0, 300.0])
def test_plot_sds_without_model_or_chains(sd_mat, temp_K, tmp_path):
    sd_mat = sd_mat.add("first", SD.from_spec(sd_mat.freqs, shape="ohmic", cutoff_cm1=100, huang_rhys=0.001))
    before = sd_mat.vals.copy()
    path = tmp_path / "standalone.png"
    plotting.plot_sds(sd_mat, temp_K=temp_K, windows={"first": (-0.002 * HARTREE_TO_CM1, 0.002 * HARTREE_TO_CM1)}, output_path=path)
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    np.testing.assert_array_equal(sd_mat.vals, before)


def test_custom_lineshape_round_trip_and_plot(sd_mat, tmp_path, monkeypatch):
    sd = SD(sd_mat.freqs, np.array([0.0, 0.0004, 0.0001, 0.0002]))
    expected = sd.vals.copy()
    modded = sd_mat.add("first", sd)
    np.testing.assert_allclose(modded.vals[0, 0], sd_mat.vals[0, 0] + expected)
    path = save_sd_mat(modded, tmp_path / "custom.h5")
    restored = load_sd_mat(path)
    assert restored.metadata == modded.metadata
    assert restored.metadata["added_sds"] == [dict(coord="first", shape="sampled")]
    np.testing.assert_allclose(restored.vals[0, 0], sd_mat.vals[0, 0] + expected)
    figures = []
    monkeypatch.setattr(plotting, "save_figure", lambda fig, path: figures.append(fig))
    plotting.plot_sds(restored, temp_K=300.0)
    fig = figures[0]
    try:
        for ax in fig.axes:
            assert len(ax.lines) == 5  # two diagonals, one cross, two guide lines
            assert not any("added SD" in line.get_label() for line in ax.lines)
        np.testing.assert_allclose(
            fig.axes[0].lines[0].get_ydata(),
            restored.vals[0, 0][1:] / (np.pi * sd_mat.freqs[1:]),
        )
    finally:
        load_matplotlib()[1].close(fig)


def test_plot_sds_uses_supplied_therm_data(sd_mat, monkeypatch):
    freqs = np.array([-0.002, -0.001, 0.001, 0.002])
    therm_sds = np.broadcast_to(np.diag([0.2, 0.3])[:, :, None], (2, 2, len(freqs))).copy()
    before = therm_sds.copy()
    figures = []
    monkeypatch.setattr(plotting, "save_figure", lambda fig, path: figures.append(fig))
    plotting.plot_sds(sd_mat, temp_K=300.0, freqs=freqs, therm_sds=therm_sds, windows={"first": (0.0, 0.003 * HARTREE_TO_CM1)})
    fig = figures[0]
    try:
        raw, processed = fig.axes
        # Supplied projection removes the cross; windows affect only the first coordinate.
        assert len(raw.lines) == len(processed.lines) == 4  # two diagonals and two guide lines
        np.testing.assert_allclose(processed.lines[0].get_ydata(), [0.2 / (np.pi * 0.001), 0.2 / (np.pi * 0.002)])
        np.testing.assert_allclose(processed.lines[1].get_ydata(), 0.3 / (np.pi * np.abs(freqs)))
        np.testing.assert_array_equal(therm_sds, before)
    finally:
        load_matplotlib()[1].close(fig)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"freqs": [0.001]}, "supplied together"),
        ({"therm_sds": np.zeros((2, 2, 1))}, "supplied together"),
        ({"freqs": [0.001], "therm_sds": np.zeros((1, 1, 1))}, "shape"),
        ({"freqs": [0.001], "therm_sds": np.full((2, 2, 1), np.nan)}, "finite"),
        ({"freqs": [0.001], "therm_sds": np.ones((2, 2, 1), dtype=complex)}, "real"),
        ({"temp_K": -1}, "must be >= 0"),
        ({"windows": {"unknown": (0, 1)}}, "coordinate labels"),
        ({"windows": {"first": (1, 0)}}, "min < max"),
        ({"windows": {"first": (np.nan, None)}}, "finite"),
        ({"windows": {"first": (0,)}}, "pair"),
        ({"freqs": [0.002, 0.001], "therm_sds": np.ones((2, 2, 2))}, "strictly increasing"),
        ({"freqs": [0.001, 0.001], "therm_sds": np.ones((2, 2, 2))}, "strictly increasing"),
    ],
)
def test_plot_sds_rejects_inconsistent_inputs(sd_mat, kwargs, message):
    with pytest.raises(ValueError, match=message):
        plotting.plot_sds(sd_mat, **{"temp_K": 300.0, **kwargs})


def test_plot_sds_requires_temperature(sd_mat):
    with pytest.raises(TypeError, match="temp_K"):
        plotting.plot_sds(sd_mat)


@pytest.mark.parametrize("overlap", [False, True])
def test_cm1_windows_crop_diagonals_and_signed_crosses_without_mutation(sd_mat, overlap, monkeypatch):
    freqs = np.array([-0.002, -0.001, 0.0, 0.001, 0.002])
    therm_sds = np.broadcast_to(np.array([[2.0, -0.5], [-0.5, 1.0]])[:, :, None], (2, 2, len(freqs)))
    windows = {"first": (None, 250.0), "second": (-250.0, None) if overlap else (300.0, None)}
    figures = []
    monkeypatch.setattr(plotting, "save_figure", lambda fig, path: figures.append(fig))
    plotting.plot_sds(sd_mat, temp_K=300, freqs=freqs, therm_sds=therm_sds, windows=windows)
    fig = figures[0]
    try:
        raw, thermal = fig.axes
        np.testing.assert_allclose(raw.lines[0].get_xdata(), [0.001 * HARTREE_TO_CM1])
        np.testing.assert_allclose(thermal.lines[0].get_xdata(), np.array([-0.002, -0.001, 0.001]) * HARTREE_TO_CM1)
        for ax in (raw, thermal):
            assert len(ax.lines) == (5 if overlap else 4)  # diagonals, optional cross, two guides
            if overlap:
                cross = ax.lines[2]
                assert np.all(cross.get_ydata() < 0)
                np.testing.assert_allclose(cross.get_xdata(), np.array([0.001] if ax is raw else [-0.001, 0.001]) * HARTREE_TO_CM1)
        np.testing.assert_array_equal(therm_sds[0, 1], np.full(len(freqs), -0.5))
    finally:
        load_matplotlib()[1].close(fig)
