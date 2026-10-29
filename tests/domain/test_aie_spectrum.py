import numpy as np
import pytest

from chain_mapping.shared.constants import HARTREE_TO_EV
from molecular_systems.lvc.molecules import METHYLENE_BLUE, PORPHIN
from molecular_systems.lvc.plotting import aie_run as run_plotting
from molecular_systems.lvc.plotting import spectrum as spectrum_plotting
from molecular_systems.lvc.plotting.spectrum import compute_continuous_ft, compute_spectrum
from plot_style import SERIES_COLORS, save_figure


@pytest.mark.parametrize("n_times", [0, 1, 7, 129])
@pytest.mark.parametrize("reverse", [False, True])
def test_continuous_ft_matches_trapezoid(n_times, reverse):
    rng = np.random.default_rng(972)
    times = np.cumsum(rng.uniform(0.1, 1.0, n_times))
    signal = rng.normal(size=n_times) + 1j * rng.normal(size=n_times)
    if reverse:
        times, signal = times[::-1], signal[::-1]
    energies = np.linspace(-2, 3, 4098)[::2]
    expected = np.array([np.trapezoid(signal * np.exp(1j * energy * times), times) for energy in energies])
    actual = compute_continuous_ft(times, signal, energies)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)
    assert compute_continuous_ft(times, signal, np.empty(0)).shape == (0,)


def test_continuous_ft_batches_signals():
    times = np.linspace(0, 300, 129)
    signals = np.array([np.exp(-times / 100 + 1j * omega * times) for omega in [0.0, 0.01, 0.02]])
    energies = np.linspace(-1, 1, 2049)
    expected = np.stack([compute_continuous_ft(times, signal, energies) for signal in signals])
    actual = compute_continuous_ft(times, signals, energies)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("include_states", [False, True])
@pytest.mark.parametrize("energy_ref", [0.0, 0.3])
def test_compute_spectrum_returns_total_and_state_spectra(include_states, energy_ref):
    times = np.array([0.0, 0.3, 1.2, 2.0])
    states = {"D1": np.exp(-times + 0.2j * times), "D2": 2 * np.exp(-times - 0.1j * times)}
    dcf = sum(states.values())

    energies, total, state_spectra = compute_spectrum(times, dcf=dcf, half_range=2.5 / HARTREE_TO_EV, state_resolved_dcfs=states if include_states else None, energy_ref=energy_ref)
    np.testing.assert_allclose(energies[[0, -1]], energy_ref + np.array([-2.5, 2.5]) / HARTREE_TO_EV)

    def expected(signal):
        kernel = np.exp(1j * energies[:, None] * times)
        return np.trapezoid(signal * kernel, times, axis=-1).real

    np.testing.assert_allclose(total, expected(dcf), rtol=1e-12, atol=1e-13)
    assert state_spectra.keys() == (states.keys() if include_states else set())
    for label, spectrum in state_spectra.items():
        np.testing.assert_allclose(spectrum, expected(states[label]), rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("conversion,unit,limits", [(None, None, (0.1, None)), (1.0, "a.u.", (None, 0.3)), (2.0, "custom", (0.1, 0.3)), (None, None, None), (HARTREE_TO_EV, "eV", None)])
@pytest.mark.parametrize("include_states", [False, True])
@pytest.mark.parametrize("energy_ref", [0.0, 0.3])
def test_plot_spectrum_converts_energy_axis(tmp_path, monkeypatch, conversion, unit, limits, include_states, energy_ref):
    plt = pytest.importorskip("matplotlib.pyplot")
    figures = []
    monkeypatch.setattr(spectrum_plotting, "save_figure", lambda fig, path, **kwargs: figures.append(fig))
    vals = np.array([1.0, 0.5, 0.2])
    times = np.array([0.0, 0.4, 2.0])
    kwargs = {} if conversion is None else {"energy_conversion_factor": conversion, "energy_unit": unit}
    energies = np.linspace(energy_ref - 2.5 / HARTREE_TO_EV, energy_ref + 2.5 / HARTREE_TO_EV, 5000)
    expected_total = np.trapezoid(vals * np.exp(1j * energies[:, None] * times), times, axis=-1).real
    spectrum_plotting.plot_spectrum_and_dcf(
        times, vals, tmp_path / "spectrum.png", half_range=2.5 / HARTREE_TO_EV, state_resolved_dcfs={"D1": 2 * vals} if include_states else None,
        energy_ref=energy_ref, energy_lims=limits, **kwargs,
    )
    fig = figures[0]
    try:
        ax = fig.axes[0]
        factor = 1.0 if conversion is None else conversion
        assert ax.get_xlabel() == ("Energy" if unit is None else f"Energy ({unit})")
        expected_curves = [expected_total, 2 * expected_total] if include_states else [expected_total]
        for line, expected in zip(ax.lines, expected_curves, strict=True):
            np.testing.assert_allclose(line.get_xdata(), energies * factor)
            np.testing.assert_allclose(line.get_ydata(), expected)
        for actual, limit in zip(ax.get_xlim(), limits if limits is not None else energies[[0, -1]] * factor, strict=True):
            if limit is not None:
                assert actual == pytest.approx(limit)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("system", [METHYLENE_BLUE, PORPHIN], ids=lambda system: system.name)
@pytest.mark.parametrize("energy_ref", [0.0, 0.3])
def test_saved_state_dcfs_are_plotted_with_model_names(system, energy_ref, tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("matplotlib")
    times = np.array([0.0, 0.3, 1.2, 2.0])
    states = {state: (i + 1) * np.exp(-times + 0.1j * i * times) for i, state in enumerate(system.states)}
    path = tmp_path / "run.h5"
    with h5py.File(path, "w") as saved:
        saved.create_group("metadata")["energy_ref"] = energy_ref
        data = saved.create_group("evolution/data")
        data["times"] = times
        data["schmidt_times"] = np.empty(0)
        data.create_group("schmidt_coeffs")
        data["dcf"] = sum(states.values())
        for state, vals in states.items():
            data[f"dcf_{state}"] = vals

    figures = []

    def capture_figure(fig, path, **kwargs):
        figures.append(fig)
        save_figure(fig, path, **kwargs)

    monkeypatch.setattr(spectrum_plotting, "save_figure", capture_figure)
    loads = []
    load_run = run_plotting.load_aie_measurements

    def count_load(h5_path):
        loads.append(h5_path)
        return load_run(h5_path)

    monkeypatch.setattr(run_plotting, "load_aie_measurements", count_load)
    paths = run_plotting.plot_aie_run(path, system, output_dir=tmp_path / "plots")
    assert loads == [path]

    assert paths["spectrum_png"].is_file()
    ax = figures[0].axes[0]
    assert ax.get_xlabel() == "Energy (eV)"
    np.testing.assert_allclose(ax.get_xlim(), energy_ref * HARTREE_TO_EV + np.array([-2.5, 2.5]))
    assert {text.get_text() for text in ax.get_legend().get_texts()} == {"Total", *system.states}
    assert [line.get_label() for line in ax.lines[1:]] == list(system.states)
    assert [line.get_color() for line in ax.lines] == list(SERIES_COLORS[: len(system.states) + 1])
    for line in ax.lines[1:]:
        expected = compute_continuous_ft(times, states[line.get_label()], line.get_xdata() / HARTREE_TO_EV).real
        np.testing.assert_allclose(line.get_ydata(), expected, rtol=1e-12, atol=1e-13)
