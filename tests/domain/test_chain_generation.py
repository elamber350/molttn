from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from _sd_inputs import methylene_blue_sds

from chain_mapping import SD, Bath, BathConfig, SDMatrix, generate_bath, load_bath, load_sd_mat
from chain_mapping.shared.constants import HARTREE_TO_CM1
from chain_mapping.spectral_densities.core import bose_occupation, therm_freqs
from molecular_systems.lvc.molecules import METHYLENE_BLUE, METHYLENE_BLUE_BLOCKS, PORPHIN
from plot_style import load_matplotlib

pytestmark = pytest.mark.integration
D1, D2, COUP = METHYLENE_BLUE.coords
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _cm1(hartree: float) -> float:
    return hartree * HARTREE_TO_CM1


def test_chain_mapping_import_is_lightweight() -> None:
    code = "import sys\nimport chain_mapping\nprint('matplotlib' in sys.modules)\n"
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")}
    result = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, env=env, check=True, capture_output=True, text=True)
    assert result.stdout.splitlines() == ["False"]


def test_core_sd_therm_and_recurrence_helpers() -> None:
    from chain_mapping.chain_coeffs import eigvals_to_jacobi

    freqs = np.array([-0.001, 0.0, 0.001, 0.002], dtype=np.float64)
    ohmic = SD.from_spec(freqs[1:], cutoff_cm1=500.0, huang_rhys=0.01, shape="ohmic").vals
    debye = SD.from_spec(freqs[1:], cutoff_cm1=500.0, huang_rhys=0.01, shape="debye").vals
    assert np.all(ohmic[:1] == 0.0) and np.all(debye[:1] == 0.0)
    assert np.all(ohmic[1:] > 0.0) and np.all(debye[1:] > 0.0)

    positive = np.array([0.001, 0.002])
    freqs, source_indices, factor = therm_freqs(positive, 0.0)
    np.testing.assert_array_equal(freqs, positive)
    np.testing.assert_array_equal(factor, [1.0, 1.0])
    freqs, source_indices, factor = therm_freqs(positive, 300.0)
    occupation = bose_occupation(positive, 300.0)
    np.testing.assert_array_equal(freqs, [-0.002, -0.001, 0.001, 0.002])
    np.testing.assert_array_equal(source_indices, [1, 0, 0, 1])
    np.testing.assert_allclose(factor, [occupation[1], occupation[0], 1 + occupation[0], 1 + occupation[1]])
    np.testing.assert_allclose(occupation, 1 / np.expm1(positive / (3.1668115634555576e-6 * 300.0)))
    freqs, source_indices, factor = therm_freqs(np.concatenate(([0.0], positive)), 0.0)
    np.testing.assert_array_equal(freqs, positive)
    np.testing.assert_array_equal(source_indices, [1, 2])
    freqs, source_indices, factor = therm_freqs(np.concatenate(([0.0], positive)), 300.0)
    np.testing.assert_array_equal(freqs, [-0.002, -0.001, 0.0, 0.001, 0.002])
    np.testing.assert_array_equal(source_indices, [2, 1, 1, 1, 2])
    np.testing.assert_allclose(factor[2], (factor[1] + factor[3]) / 2)

    diag, offdiag = eigvals_to_jacobi(np.array([1.0, 3.0]), np.array([0.25, 0.75]), n_coeffs=2)
    np.testing.assert_allclose(diag, [2.5, 1.5])
    np.testing.assert_allclose(offdiag, [0.75**0.5])


def test_config_coord_windows() -> None:
    config = BathConfig(temp_K=0.0, therm_freq_window_cm1_by_coord={D1: (200.0, None), D2: (None, 500.0)})
    assert config.window_cm1(D1) == (200.0, np.inf)
    assert config.window_cm1(D2) == (-np.inf, 500.0)
    assert config.window_cm1(COUP) == (-np.inf, np.inf)
    assert BathConfig(temp_K=0.0, therm_freq_window_cm1_by_coord={}).window_cm1(D1) == (-np.inf, np.inf)
    with pytest.raises(ValueError, match="gauge must be one of"):
        BathConfig(therm_freq_window_cm1_by_coord={}, temp_K=0.0, gauge="diagonal")


@pytest.mark.parametrize("bounds", [(3.0, 3.0), (4.0, 3.0), (float("nan"), None), (None, float("nan")), (1.0,), (1.0, 2.0, 3.0)])
def test_config_rejects_invalid_windows(bounds) -> None:
    with pytest.raises(ValueError, match="min < max|must be a .* pair|must be finite"):
        BathConfig(temp_K=0.0, therm_freq_window_cm1_by_coord={D1: bounds})


@pytest.mark.parametrize("temp_K", [-1.0, float("inf"), float("nan")])
def test_config_rejects_invalid_temperatures(temp_K: float) -> None:
    with pytest.raises(ValueError):
        BathConfig(therm_freq_window_cm1_by_coord={}, temp_K=temp_K)


def test_config_requires_temperature() -> None:
    with pytest.raises(TypeError, match="temp_K"):
        BathConfig(therm_freq_window_cm1_by_coord={})


@pytest.fixture
def plotted_spectra(monkeypatch):
    from chain_mapping.spectral_densities import plotting

    captured = {}
    monkeypatch.setattr(plotting, "plot_sds", lambda sd_mat, **kwargs: captured.update(kwargs))
    return captured


def test_windows_restrict_each_coord_and_keep_cross_only_on_their_overlap(tmp_path, plotted_spectra) -> None:
    config = BathConfig(
        n_coeffs=3,
        temp_K=0.0,
        therm_freq_window_cm1_by_coord={D1: (_cm1(0.002), _cm1(0.003)), D2: (_cm1(0.0005), _cm1(0.0015)), COUP: (_cm1(0.0015), _cm1(0.0025))},
    )
    result = generate_bath(methylene_blue_sds(), config, output_dir=tmp_path, correlation_blocks=METHYLENE_BLUE_BLOCKS)
    freqs, therm_sds, windows = (plotted_spectra[key] for key in ("freqs", "therm_sds", "windows"))
    assert windows[D1] == config.window_cm1(D1)
    inside = {coord: (freqs >= windows[coord][0] / HARTREE_TO_CM1) & (freqs <= windows[coord][1] / HARTREE_TO_CM1) for coord in METHYLENE_BLUE.coords}
    for i, coord in enumerate(METHYLENE_BLUE.coords):
        assert np.all(therm_sds[i, i, ~inside[coord]] == 0)
        assert np.all(therm_sds[i, i, inside[coord]] > 0)
    # Disjoint D1/D2 windows remove the cross SD and therefore every long-range coupling prof.
    assert not np.any(therm_sds[0, 1])
    assert all(not record.lrc_coords for record in result.chains)
    assert result.metadata["freq_windows_cm1"][D1] == pytest.approx([_cm1(0.002), _cm1(0.003)])


@pytest.mark.parametrize("temp_K", [0.0, 300.0])
def test_common_window_restricts_all_coords(temp_K: float, tmp_path, plotted_spectra) -> None:
    window = (-_cm1(0.002), _cm1(0.002))
    generate_bath(
        methylene_blue_sds(),
        BathConfig(n_coeffs=3, temp_K=temp_K, therm_freq_window_cm1_by_coord=dict.fromkeys(METHYLENE_BLUE.coords, window)),
        output_dir=tmp_path,
        correlation_blocks=METHYLENE_BLUE_BLOCKS,
    )
    freqs, therm_sds = plotted_spectra["freqs"], plotted_spectra["therm_sds"]
    outside = (freqs < -0.002) | (freqs > 0.002)
    assert np.any(outside) and np.any(therm_sds)
    assert not np.any(therm_sds[:, :, outside])


def test_generate_with_and_without_saving_and_load_return_the_same_bath_data(tmp_path):
    sd_mat = methylene_blue_sds()
    config = BathConfig(therm_freq_window_cm1_by_coord={}, n_coeffs=3, temp_K=300)
    built = generate_bath(sd_mat, config, correlation_blocks=METHYLENE_BLUE_BLOCKS, output_dir=None)
    generated = generate_bath(sd_mat, config, output_dir=tmp_path, plot=False, correlation_blocks=METHYLENE_BLUE_BLOCKS)
    loaded = load_bath(tmp_path / "bath.hdf5")
    assert type(built) is type(generated) is type(loaded) is Bath
    for bath in (generated, loaded):
        assert bath.gauge == built.gauge
        assert bath.correlation_blocks == built.correlation_blocks
        assert bath.metadata == built.metadata
        for expected, actual in zip(built.chains, bath.chains, strict=True):
            assert actual.sources == expected.sources
            assert actual.temp_K == expected.temp_K
            assert actual.gauge == expected.gauge
            np.testing.assert_array_equal(actual.ose_prof, expected.ose_prof)
            np.testing.assert_array_equal(actual.nnc_prof, expected.nnc_prof)
            np.testing.assert_array_equal(actual.lrc_profs, expected.lrc_profs)


@pytest.mark.parametrize("scales", [(1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)])
@pytest.mark.parametrize("temp_K", [0.0, 300.0])
def test_zero_coords_are_rejected(scales, temp_K) -> None:
    with pytest.raises(ValueError, match="has no chain"):
        generate_bath(
            methylene_blue_sds(scales), BathConfig(therm_freq_window_cm1_by_coord={}, n_coeffs=4, temp_K=temp_K),
            correlation_blocks=METHYLENE_BLUE_BLOCKS, output_dir=None,
        )


def test_generate_without_output_writes_no_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bath = generate_bath(
        methylene_blue_sds(), BathConfig(therm_freq_window_cm1_by_coord={}, n_coeffs=3, temp_K=300),
        output_dir=None, plot=True, export_sds=True,
    )
    assert isinstance(bath, Bath)
    assert bath.chains
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("gauge", "sources"), [("cholesky_lower", {D1: (D2,), D2: ()}), ("cholesky_upper", {D1: (), D2: (D1,)}), ("symmetric", {D1: (D2,), D2: (D1,)})])
def test_gauges_set_long_range_sources_and_are_stored(tmp_path: Path, gauge: str, sources) -> None:
    pytest.importorskip("matplotlib")
    path = tmp_path / "bath.hdf5"
    result = generate_bath(
        methylene_blue_sds(), BathConfig(therm_freq_window_cm1_by_coord={}, n_coeffs=3, temp_K=0.0, gauge=gauge),
        output_dir=path.parent, plot=True, correlation_blocks=METHYLENE_BLUE_BLOCKS,
    )
    assert {record.anchor: record.lrc_coords for record in result.chains} == {**sources, COUP: ()}
    loaded = load_bath(path)
    assert result.gauge == loaded.gauge == gauge
    assert all(chain.gauge == gauge for bath in (result, loaded) for chain in bath.chains)
    assert (tmp_path / "sd_plot.png").is_file() and (tmp_path / "chain_params.png").is_file()


@pytest.mark.parametrize("temp_K", [0.0, 300.0])
def test_added_sds_preserve_correlations_and_are_exported(tmp_path: Path, temp_K: float) -> None:
    pytest.importorskip("matplotlib")
    source = methylene_blue_sds((1.0, 1.4, -0.5, 0.8))
    original = source.vals.copy()
    modded = source.add(D1, SD.from_spec(source.freqs, shape="debye", cutoff_cm1=30, huang_rhys=0.0001))
    modded = modded.add(D2, SD.from_spec(modded.freqs, shape="debye", cutoff_cm1=50, huang_rhys=0.002))
    modded = modded.add(D1, SD.from_spec(modded.freqs, shape="ohmic", cutoff_cm1=100, huang_rhys=0.0004))
    np.testing.assert_array_equal(source.vals, original)
    assert "added_sds" not in source.metadata
    output_dir = tmp_path / "nested" / "outputs"
    result = generate_bath(
        modded, BathConfig(therm_freq_window_cm1_by_coord={}, n_coeffs=3, temp_K=temp_K),
        output_dir=output_dir, plot=True, export_sds=True,
        correlation_blocks=METHYLENE_BLUE_BLOCKS,
    )

    omega = source.freqs
    d1_added = SD.from_spec(omega, cutoff_cm1=30, huang_rhys=0.0001, shape="debye").vals + SD.from_spec(omega, cutoff_cm1=100, huang_rhys=0.0004, shape="ohmic").vals
    d2_added = SD.from_spec(omega, cutoff_cm1=50, huang_rhys=0.002, shape="debye").vals
    np.testing.assert_allclose(modded.vals[0, 0], source.vals[0, 0] + d1_added)
    np.testing.assert_allclose(modded.vals[1, 1], source.vals[1, 1] + d2_added)
    np.testing.assert_allclose(modded.vals[2, 2], source.vals[2, 2])

    def correlation(sd_mat):
        return sd_mat.vals[0, 1] / np.sqrt(sd_mat.vals[0, 0] * sd_mat.vals[1, 1])

    np.testing.assert_allclose(correlation(modded), correlation(source))
    assert result.metadata["sd_metadata"]["added_sds"][0] == dict(coord=D1, shape="debye", cutoff_cm1=30.0, huang_rhys=0.0001)
    assert {path.name for path in output_dir.iterdir()} == {"bath.hdf5", "sd_mat.h5", "sd_plot.png", "chain_params.png"}
    exported = load_sd_mat(output_dir / "sd_mat.h5")
    np.testing.assert_array_equal(exported.vals, modded.vals)
    assert exported.metadata["modded_coords"] == [D1, D2]
    assert len(exported.metadata["added_sds"]) == 3
    assert exported.metadata == modded.metadata
    assert load_bath(output_dir / "bath.hdf5").metadata["sd_metadata"] == modded.metadata
    # Further additions after an SD round trip retain the full history.
    again = exported.add(COUP, SD.from_spec(exported.freqs, shape="ohmic", cutoff_cm1=100, huang_rhys=0.001))
    assert len(again.metadata["added_sds"]) == 4
    assert again.metadata["modded_coords"] == sorted([D1, D2, COUP])
    assert len(exported.metadata["added_sds"]) == 3


def test_added_sds_rescale_every_cross_of_a_coord() -> None:
    freqs = np.array([0.001, 0.002])
    rng = np.random.default_rng(3)
    factors = rng.normal(size=(10, 10, 2)) * 1e-3
    sd_matrix = np.einsum("ikf,jkf->ijf", factors, factors)
    sd_mat = SDMatrix(freqs, sd_matrix, PORPHIN.coords)
    modded = sd_mat.add("Qx_Bx", SD.from_spec(sd_mat.freqs, shape="ohmic", cutoff_cm1=200, huang_rhys=0.01))
    diag = np.einsum("iif->if", sd_matrix)
    new_diag = np.einsum("iif->if", modded.vals)
    i = PORPHIN.coords.index("Qx_Bx")
    assert np.all(new_diag[i] > diag[i])
    np.testing.assert_allclose(np.delete(new_diag, i, axis=0), np.delete(diag, i, axis=0))
    np.testing.assert_allclose(
        modded.vals / np.sqrt(new_diag[:, None, :] * new_diag[None, :, :]), sd_matrix / np.sqrt(diag[:, None, :] * diag[None, :, :])
    )
    assert np.all(np.linalg.eigvalsh(np.moveaxis(modded.vals, -1, 0)) > -1e-15)


def test_added_sds_preserve_zero_and_negative_correlations() -> None:
    omega = np.array([0.001, 0.002, 0.003])
    sd_matrix = np.zeros((3, 3, 3))
    sd_matrix[0, 0], sd_matrix[1, 1] = [0.0, 0.0, 1.0], [0.0, 1.0, 2.0]
    sd_matrix[0, 1] = sd_matrix[1, 0] = [0.0, 0.0, -0.5]
    raw = SDMatrix(omega, sd_matrix, METHYLENE_BLUE.coords)
    modded = raw.add(D1, SD.from_spec(raw.freqs, shape="debye", cutoff_cm1=30, huang_rhys=0.0001))
    modded = modded.add(D2, SD.from_spec(modded.freqs, shape="ohmic", cutoff_cm1=50, huang_rhys=0.002))
    d1, d2, cross = (modded.vals[i, j] for i, j in ((0, 0), (1, 1), (0, 1)))
    np.testing.assert_array_equal(cross[:2], [0.0, 0.0])
    assert cross[2] / np.sqrt(d1[2] * d2[2]) == pytest.approx(-0.5 / np.sqrt(2.0))
    unchanged = raw.add(D1, SD.from_spec(raw.freqs, shape="debye", cutoff_cm1=30, huang_rhys=0))
    unchanged = unchanged.add(D2, SD.from_spec(unchanged.freqs, shape="ohmic", cutoff_cm1=50, huang_rhys=0))
    np.testing.assert_allclose(unchanged.vals, raw.vals)


@pytest.mark.parametrize("coord", ["", "d1", None])
def test_added_sd_rejects_unknown_coord(coord) -> None:
    source = methylene_blue_sds()
    with pytest.raises(ValueError, match="Unknown added SD coord"):
        source.add(coord, SD(source.freqs, source.vals[0, 0]))


def test_reorg_diagnostics_failure_still_returns_a_bath(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from chain_mapping import SD

    def fail(*args, **kwargs):
        raise ValueError("bad spectral density")

    monkeypatch.setattr(SD, "reorg_energy_cm1", fail)
    bath = generate_bath(methylene_blue_sds(), BathConfig(therm_freq_window_cm1_by_coord={}, n_coeffs=2, temp_K=0.0), correlation_blocks=METHYLENE_BLUE_BLOCKS, output_dir=None)
    assert isinstance(bath, Bath) and bath.chains
    output = capsys.readouterr().out
    assert "Warning: failed to compute reorganization diagnostics: bad spectral density" in output


def test_generate_defaults_to_overwrite_and_plot(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    path = output_dir / "bath.hdf5"
    config = BathConfig(therm_freq_window_cm1_by_coord={}, n_coeffs=2, temp_K=0.0)
    path.write_bytes(b"old coefficients")
    generate_bath(methylene_blue_sds(), config, correlation_blocks=METHYLENE_BLUE_BLOCKS)
    assert capsys.readouterr().out.count("Omega (cm^-1):") == len(methylene_blue_sds().coords)
    assert load_bath(path).chains
    assert (output_dir / "sd_plot.png").is_file()
    assert (output_dir / "chain_params.png").is_file()
    with pytest.raises(FileExistsError):
        generate_bath(methylene_blue_sds(), config, overwrite=False, correlation_blocks=METHYLENE_BLUE_BLOCKS)
    capsys.readouterr()
    for plot_path in output_dir.glob("*.png"):
        plot_path.unlink()
    generate_bath(methylene_blue_sds(), config, plot=False, correlation_blocks=METHYLENE_BLUE_BLOCKS)
    assert capsys.readouterr().out.count("Omega (cm^-1):") == len(methylene_blue_sds().coords)
    assert not list(output_dir.glob("*.png"))


def test_sd_plot_linear_region_occupies_sixty_percent(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("matplotlib")
    from chain_mapping.spectral_densities import plotting

    def check_figure(fig, path):
        try:
            for ax in fig.axes[:2]:
                assert ax.get_yscale() == "symlog"
                transform = ax.yaxis.get_transform()
                bounds = transform.transform(np.array(ax.get_ylim()))
                linear = transform.transform(np.array([-10.0, -5.0, 0.0, 5.0, 10.0]))
                assert (linear[-1] - linear[0]) / (bounds[1] - bounds[0]) == pytest.approx(0.6)
                np.testing.assert_allclose(np.diff(linear), np.full(4, linear[3] - linear[2]))
                log = transform.transform(np.array([-1000.0, -100.0, -10.0, 10.0, 100.0, 1000.0]))
                assert log[1] - log[0] == pytest.approx(log[2] - log[1])
                assert log[4] - log[3] == pytest.approx(log[5] - log[4])
        finally:
            load_matplotlib()[1].close(fig)

    monkeypatch.setattr(plotting, "save_figure", check_figure)
    plotting.plot_sds(methylene_blue_sds(), temp_K=0.0)


def test_config_requires_therm_frequency_windows():
    with pytest.raises(TypeError, match="therm_freq_window_cm1_by_coord"):
        BathConfig(temp_K=0.0)


@pytest.mark.parametrize("windows", [None, (-100.0, 600.0), [], "all"])
def test_config_requires_dictionary_windows(windows):
    with pytest.raises(TypeError, match="must be a dictionary"):
        BathConfig(temp_K=0.0, therm_freq_window_cm1_by_coord=windows)
