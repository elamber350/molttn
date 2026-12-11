from dataclasses import replace

import h5py
import numpy as np
import pytest
from _molecules import PORPHIN
from _sd_inputs import methylene_blue_sds

from chain_mapping import SD, BathConfig, SDMatrix, load_sd_mat, save_sd_mat
from chain_mapping.shared.constants import HARTREE_TO_CM1
from chain_mapping.shared.validation import validate as chain_validate


def test_sd_from_spec_analytical_shapes_and_gaussian_reorg():
    cutoff = 500.0
    cutoff_au = cutoff / HARTREE_TO_CM1
    freqs = np.array([0.0, 1.0, 2.0]) * cutoff_au
    for shape, expected in (("debye", [0.01, 0.008]), ("ohmic", [np.pi * 0.01 / np.e, np.pi * 0.02 / np.e**2])):
        vals = SD.from_spec(freqs, cutoff_cm1=cutoff, huang_rhys=0.01, shape=shape).vals
        assert vals[0] == 0.0
        np.testing.assert_allclose(vals[1:], np.array(expected) * cutoff_au)
        np.testing.assert_array_equal(SD.from_spec(freqs, cutoff_cm1=cutoff, huang_rhys=0.0, shape=shape).vals, 0.0)

    gauss = SD.from_spec(freqs, shape="gaussian", cutoff_cm1=cutoff, sigma_cm1=cutoff, huang_rhys=0.2)
    expected_center = np.pi * 0.2 * cutoff_au / (np.sqrt(np.pi / 2) * (1 + 0.6826894921370859))
    assert gauss.vals[0] == 0.0
    np.testing.assert_allclose(gauss.vals[1:], [expected_center, 2 * expected_center * np.exp(-0.5)])
    np.testing.assert_array_equal(SD.from_spec(freqs, shape="gaussian", cutoff_cm1=cutoff, sigma_cm1=cutoff, huang_rhys=0.0).vals, 0.0)

    for width_ratio in (0.1, 3.0):
        sigma_cm1 = width_ratio * 100.0
        grid = np.linspace(1e-9, 100.0 + 10 * sigma_cm1, 20001) / HARTREE_TO_CM1
        sd = SD.from_spec(grid, shape="gaussian", cutoff_cm1=100.0, sigma_cm1=sigma_cm1, huang_rhys=0.2)
        assert sd.reorg_energy_cm1() == pytest.approx(0.2 * 100.0, rel=1e-7)


def test_sd_band_parameters_and_windowing():
    for freqs, vals, temp_K, center, quarter_width in (
        ([0, 100, 300, 500], [0, 1, 2, 0], 0.0, 200, 50),
        ([-500, -100, 0, 300, 700], [0, 1, 0, 2, 0], 300.0, 100, 100),
        ([0, 100], [0, 0], 0.0, 0, 0),
        ([], [], 0.0, 0, 0),
    ):
        sd = SD(np.asarray(freqs) / HARTREE_TO_CM1, vals, temp_K=temp_K)
        assert sd.band_center_cm1() == pytest.approx(center)
        assert sd.quarter_bandwidth_cm1() == pytest.approx(quarter_width)

    freqs = np.array([100.0, 200.0, 300.0]) / HARTREE_TO_CM1
    sd = SD(freqs, [-1.0, -2.0, -3.0], temp_K=300.0)
    windowed = sd.window(lower_cm1=100, upper_cm1=200)
    assert windowed.temp_K == 300.0
    np.testing.assert_array_equal(windowed.freqs, freqs[:2])
    np.testing.assert_array_equal(windowed.vals, [-1.0, -2.0])
    empty = SD([-0.001, 0.001], [1.0, 2.0], temp_K=300.0).window(lower_cm1=0, upper_cm1=1)
    assert len(empty.freqs) == 0 and np.isnan(empty.reorg_energy_cm1())


def test_sd_reorg_energy_windows_and_edge_cases():
    for temp_K, lower, upper, expected in (
        (0.0, None, None, 600.0),
        (0.0, 150.0, 350.0, 200.0),
        (300.0, -350.0, -150.0, 200.0),
        (300.0, -350.0, 350.0, 1200.0),
    ):
        freqs = np.arange(-400.0, 401.0, 100.0) / HARTREE_TO_CM1
        if temp_K == 0:
            freqs = freqs[freqs >= 0]
        sd = SD(freqs, 2 * np.pi * np.abs(freqs), temp_K=temp_K)
        assert sd.reorg_energy_cm1(lower_cm1=lower, upper_cm1=upper) == pytest.approx(expected)

    # Fewer than two nonzero samples -> NaN; tiny positive frequency kept at lower_cm1=0.
    sd0 = SD(np.arange(0.0, 301.0, 100.0) / HARTREE_TO_CM1, 2 * np.pi * np.arange(0.0, 301.0, 100.0) / HARTREE_TO_CM1)
    assert np.isnan(sd0.reorg_energy_cm1(lower_cm1=0, upper_cm1=50))
    assert np.isnan(sd0.reorg_energy_cm1(lower_cm1=300, upper_cm1=100))
    tiny = np.array([0.0, 1e-15, 1.0]) / HARTREE_TO_CM1
    assert SD(tiny, 2 * np.pi * tiny).reorg_energy_cm1(lower_cm1=0) == pytest.approx(2.0)


def test_sd_matrix_add_cross_correlation_scaling_and_immutability():
    freqs, vals = np.array([0.001]), np.array([[[1.0], [-1.0]], [[-1.0], [4.0]]])
    source = SDMatrix(freqs, vals, ("a", "b"))
    freqs[0], vals[0, 0, 0] = 0.99, 99.0
    np.testing.assert_array_equal(source.vals[0, 0], [1.0])
    with pytest.raises(ValueError, match="read-only"):
        source.vals[...] = 0.0

    extra = SD([0.001], [3.0])
    scaled = source.add("a", extra)
    unscaled = source.add("a", extra, renormalize_cross_sds=False)
    np.testing.assert_array_equal(scaled.vals, [[[4.0], [-2.0]], [[-2.0], [4.0]]])
    np.testing.assert_array_equal(unscaled.vals, [[[4.0], [-1.0]], [[-1.0], [4.0]]])
    assert "added_sds" not in source.metadata

    # Multi-coordinate rescaling preserves correlation coefficients and PSD property.
    rng = np.random.default_rng(3)
    factors = rng.normal(size=(10, 10, 2)) * 1e-3
    sd_matrix = np.einsum("ikf,jkf->ijf", factors, factors)
    full = SDMatrix([0.001, 0.002], sd_matrix, PORPHIN.coords)
    modded = full.add("Qx_Bx", SD.from_spec(full.freqs, shape="ohmic", cutoff_cm1=200, huang_rhys=0.01))
    diag, new_diag = np.einsum("iif->if", sd_matrix), np.einsum("iif->if", modded.vals)
    np.testing.assert_allclose(modded.vals / np.sqrt(new_diag[:, None, :] * new_diag[None, :, :]), sd_matrix / np.sqrt(diag[:, None, :] * diag[None, :, :]))
    assert np.all(np.linalg.eigvalsh(np.moveaxis(modded.vals, -1, 0)) > -1e-15)


def test_sd_and_sd_matrix_validation():
    eye2 = np.repeat(np.eye(2)[:, :, None], 2, axis=-1)
    for bad in (
        {"freqs": [0.002, 0.001]},
        {"freqs": [-0.001, 0.001]},
        {"coords": ("a", "a")},
        {"coords": ("a", "1b")},
        {"vals": np.zeros((2, 2, 3))},
        {"vals": np.ones((2, 2, 2), dtype=complex)},
        {"vals": [[[1.0, 1.0], [0.5, 0.5]], [[0.0, 0.0], [1.0, 1.0]]]},
        {"vals": [[[1.0, 1.0], [2.0, 2.0]], [[2.0, 2.0], [1.0, 1.0]]]},
        {"metadata": {"source": np.nan}},
    ):
        with pytest.raises(ValueError):
            SDMatrix(**({"freqs": [0.001, 0.002], "coords": ("a", "b"), "vals": eye2} | bad))

    with pytest.raises(ValueError, match="Negative frequencies require temp_K > 0"):
        SD([-0.001, 0.001], [0.0, 1.0], temp_K=0.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        SD([0.002, 0.001], [1.0, 1.0])
    with pytest.raises(ValueError, match="unsupported added SD shape"):
        SD.from_spec([0.001], shape="unknown", cutoff_cm1=100, huang_rhys=0.1)
    with pytest.raises(ValueError, match="sigma_cm1"):
        SD.from_spec([0.001], shape="ohmic", cutoff_cm1=100, huang_rhys=0.1, sigma_cm1=10)
    with pytest.raises(ValueError, match="temp_K=0"):
        SDMatrix([0.0, 0.001], [[[0.0, 1.0]]], ("a",)).add("a", SD([0.0, 0.001], [0.0, 1.0], temp_K=300.0))


@pytest.mark.integration
def test_sd_matrix_hdf5_roundtrip_reordering_and_history(tmp_path):
    original = replace(methylene_blue_sds((1.0, 1.4, -0.5, 0.8)), metadata={"source": "example"})
    modded = original.add("D1", SD.from_spec(original.freqs, shape="gaussian", cutoff_cm1=100.0, sigma_cm1=30.0, huang_rhys=0.2))
    path = save_sd_mat(modded, tmp_path / "sd_mat.h5")

    loaded = load_sd_mat(path)
    np.testing.assert_array_equal(loaded.vals, modded.vals)
    assert loaded.metadata == modded.metadata
    assert loaded.metadata["added_sds"] == [dict(coord="D1", shape="gaussian", cutoff_cm1=100.0, sigma_cm1=30.0, huang_rhys=0.2)]

    shuffled = loaded.in_order(("D1_D2", "D2", "D1"))
    np.testing.assert_array_equal(shuffled.vals[2, 1], modded.vals[0, 1])

    with pytest.raises(FileExistsError):
        save_sd_mat(modded, path)
    with pytest.raises(ValueError, match="Expected coords"):
        loaded.in_order(("D1", "D2", "unknown"))
    with h5py.File(path, "a") as handle:
        del handle["sd_mat"]
    with pytest.raises(ValueError, match="Missing required SD datasets"):
        load_sd_mat(path)


def test_chain_validation_and_bath_config_normalization():
    assert type(chain_validate(2.0, dtype=int)) is int
    with pytest.raises(TypeError):
        chain_validate(True)
    config = BathConfig(n_coeffs=2.0, temp_K=0, therm_freq_window_cm1_by_coord={"bath": (-float("inf"), float("inf"))})
    assert type(config.n_coeffs) is int and type(config.temp_K) is float
    assert config.window_cm1("bath") == (-float("inf"), float("inf"))
    with pytest.raises(TypeError, match="Frequency window"):
        BathConfig(temp_K=0, therm_freq_window_cm1_by_coord={"bath": (True, None)})
