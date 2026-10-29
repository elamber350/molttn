import runpy
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from _sd_inputs import methylene_blue_sds

from chain_mapping import SD, BathConfig, SDMatrix, generate_bath, load_sd_mat, save_sd_mat
from molecular_systems.lvc.molecules import PORPHIN, PORPHIN_BLOCKS

COORDS = PORPHIN.coords

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("invalid", ["grid", "columns"])
def test_legacy_converter_preserves_spectra_and_validates_source_files(tmp_path, invalid):
    script = Path(__file__).resolve().parents[2] / "scripts/methylene_blue/legacy_sd_convert/legacy_diabatic_sd_converter.py"
    convert = runpy.run_path(str(script))["convert"]
    original = methylene_blue_sds((1.0, 1.4, -0.5, 0.8))
    for filename, i, j in (("s1.dat", 0, 0), ("s2.dat", 1, 1), ("cross.dat", 0, 1), ("coup.dat", 2, 2)):
        np.savetxt(tmp_path / filename, np.column_stack((original.freqs, original.vals[i, j])))
    path = convert(tmp_path)
    restored = load_sd_mat(path)
    assert restored.coords == original.coords
    np.testing.assert_array_equal(restored.freqs, original.freqs)
    np.testing.assert_array_equal(restored.vals, original.vals)
    assert len(restored.metadata["source_files"]) == 4
    before = path.read_bytes()
    if invalid == "grid":
        data = np.column_stack((original.freqs + 0.0001, original.vals[0, 1]))
        message = "same frequency grid"
    else:
        data = np.column_stack((original.freqs, original.vals[0, 1], original.vals[0, 1]))
        message = "two columns"
    np.savetxt(tmp_path / "cross.dat", data)
    with pytest.raises(ValueError, match=message):
        convert(tmp_path)
    assert path.read_bytes() == before


def test_sd_roundtrip_and_reordering_preserve_signed_physical_data(tmp_path):
    original = replace(methylene_blue_sds((1.0, 1.4, -0.5, 0.8)), metadata={"source": "example"})
    path = save_sd_mat(original, tmp_path / "sd_mat.h5")
    with h5py.File(path, "r") as handle:
        assert set(handle.attrs) == {"metadata_json"}
        assert set(handle) == {"freqs", "coords", "sd_mat"}
        np.testing.assert_array_equal(handle["sd_mat"][...], original.vals)
    loaded = load_sd_mat(path)
    sd = SD(loaded.freqs, loaded.vals[0, 0])
    assert not np.shares_memory(sd.vals, loaded.vals)
    np.testing.assert_array_equal(loaded.vals, original.vals)
    assert loaded.metadata == original.metadata
    coords = ("D1_D2", "D2", "D1")
    shuffled = loaded.in_order(coords=coords)
    np.testing.assert_array_equal(shuffled.vals[2, 1], original.vals[0, 1])
    with pytest.raises(FileExistsError):
        save_sd_mat(original, path)
    with pytest.raises(ValueError, match="Expected coords"):
        loaded.in_order(("D1", "D2", "unknown"))
    assert np.all(loaded.vals[0, 1] < 0)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"freqs": [0.001] * 6}, "increasing"),
        ({"coords": ("D1", "D1", "V")}, "unique"),
        ({"vals": np.zeros((2, 2, 6))}, "shape"),
        ({"vals": np.full((3, 3, 6), np.nan)}, "finite"),
        ({"vals": np.ones((3, 3, 6), dtype=complex)}, "real"),
    ],
)
def test_invalid_sd_inputs_fail_before_overwriting(tmp_path, change, message):
    original = methylene_blue_sds()
    path = save_sd_mat(original, tmp_path / "sd_mat.h5")
    before = path.read_bytes()
    with pytest.raises(ValueError, match=message):
        save_sd_mat(SDMatrix(**{
            "freqs": original.freqs,
            "coords": original.coords,
            "vals": original.vals,
            **change,
        }), path, overwrite=True)
    assert path.read_bytes() == before


def test_matrix_checks_use_full_positive_semidefiniteness_and_symmetry():
    sd_matrix = np.full((3, 3, 6), -0.9)
    sd_matrix[np.arange(3), np.arange(3)] = 1
    with pytest.raises(ValueError, match="positive semidefinite"):
        SDMatrix(methylene_blue_sds().freqs, sd_matrix, methylene_blue_sds().coords)
    sd_matrix = methylene_blue_sds().vals.copy()
    sd_matrix[0, 1] = 0
    with pytest.raises(ValueError, match="symmetric"):
        SDMatrix(methylene_blue_sds().freqs, sd_matrix, methylene_blue_sds().coords)


@pytest.mark.parametrize("dataset", ["freqs", "coords", "sd_mat"])
def test_reader_rejects_missing_datasets(tmp_path, dataset):
    path = save_sd_mat(methylene_blue_sds(), tmp_path / "sd_mat.h5")
    with h5py.File(path, "a") as handle:
        del handle[dataset]
    with pytest.raises(ValueError, match="Missing required SD datasets"):
        load_sd_mat(path)


def test_roundtrip_preserves_coords_signed_sds_and_metadata(tmp_path):
    freqs = np.linspace(0.001, 0.004, 4)
    sd_matrix = np.repeat(np.eye(10)[:, :, None], 4, axis=-1) * 0.0001
    sd_matrix[0, 1] = sd_matrix[1, 0] = -0.00002
    original = SDMatrix(freqs, sd_matrix, COORDS, metadata={"source": "test"})
    path = save_sd_mat(original.in_order(COORDS[::-1]), tmp_path / "sd_mat.h5")
    loaded = load_sd_mat(path).in_order(COORDS)
    assert loaded.metadata == {"source": "test"}
    np.testing.assert_array_equal(loaded.vals, sd_matrix)
    config = BathConfig(therm_freq_window_cm1_by_coord={}, temp_K=300, n_coeffs=3)
    before = generate_bath(original, config, correlation_blocks=PORPHIN_BLOCKS, output_dir=None)
    assert "units" not in before.metadata
    assert "quadrature" not in before.metadata
    after = generate_bath(loaded, config, correlation_blocks=PORPHIN_BLOCKS, output_dir=None)
    for left, right in zip(before.chains, after.chains, strict=True):
        assert left.sources == right.sources
        np.testing.assert_array_equal(left.ose_prof, right.ose_prof)
        np.testing.assert_array_equal(left.nnc_prof, right.nnc_prof)
        np.testing.assert_array_equal(left.lrc_profs, right.lrc_profs)

