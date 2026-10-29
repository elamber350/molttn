from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from _system_helpers import methylene_blue_coeffs

from chain_mapping import Bath, ChainCoeffs, load_bath, save_bath
from molecular_systems.lvc.molecules import METHYLENE_BLUE, METHYLENE_BLUE_BLOCKS, PORPHIN_BLOCKS


def _porphin_coeffs() -> Bath:
    chain = ChainCoeffs("Qx", np.array([0.01, 0.02]), np.array([0.003, 0.004]), (np.array([0.001, -0.002]),), lrc_coords=("Qy",), temp_K=300.0)
    return Bath((chain,), metadata={"note": "x"}, correlation_blocks=PORPHIN_BLOCKS)


@pytest.mark.parametrize("bath", [methylene_blue_coeffs(chain_len=3), _porphin_coeffs()], ids=["methylene_blue", "porphin"])
def test_roundtrip_preserves_chains_gauge_correlation_blocks_and_metadata(tmp_path: Path, bath: Bath) -> None:
    path = save_bath(bath, tmp_path / "coeffs.h5")
    loaded = load_bath(path, temp_K=bath.temp_K)

    with h5py.File(path, "r") as handle:
        assert set(handle) == {"anchors", "chains"}
        assert set(handle.attrs) == {"correlation_blocks", "metadata_json"}
        assert json.loads(handle.attrs["correlation_blocks"]) == [list(block) for block in bath.correlation_blocks]
        assert tuple(handle["anchors"].asstr()[...]) == tuple(record.anchor for record in bath.chains)
        for group in handle["chains"].values():
            assert set(group) == {"temp_K", "gauge", "ose_prof", "nnc_prof", "lrc_profs", "lrc_coords"}
            assert group["gauge"].asstr()[()] == bath.gauge
    assert (loaded.correlation_blocks, loaded.gauge, loaded.temp_K, loaded.metadata) == (
        bath.correlation_blocks, bath.gauge, bath.temp_K, bath.metadata,
    )
    for saved, original in zip(loaded.chains, bath.chains, strict=True):
        assert saved.temp_K == original.temp_K == loaded.temp_K
        assert saved.gauge == original.gauge == loaded.gauge
        assert (saved.anchor, saved.lrc_coords) == (original.anchor, original.lrc_coords)
        np.testing.assert_array_equal(saved.ose_prof, original.ose_prof)
        np.testing.assert_array_equal(saved.nnc_prof, original.nnc_prof)
        np.testing.assert_array_equal(np.asarray(saved.lrc_profs), np.asarray(original.lrc_profs))
    with pytest.raises(FileExistsError):
        save_bath(bath, path)
    save_bath(bath, path, overwrite=True)


def test_coeffs_reject_duplicate_anchors() -> None:
    bath = _porphin_coeffs()
    with pytest.raises(ValueError, match="anchors must be unique"):
        replace(bath, chains=bath.chains * 2)


def test_loader_rejects_wrong_temperature(tmp_path: Path) -> None:
    path = save_bath(methylene_blue_coeffs(), tmp_path / "coeffs.h5")
    with pytest.raises(ValueError, match="Temperature mismatch"):
        load_bath(path, temp_K=300.0)


def test_coeffs_reject_unknown_sources_and_correlation_blocks_crossings() -> None:
    chain = ChainCoeffs("D1", np.array([0.1]), np.array([0.01]), (np.array([0.02]),), lrc_coords=("Qx",), temp_K=0.0)
    with pytest.raises(ValueError, match="Unknown bath coordinate"):
        Bath((chain,), correlation_blocks=METHYLENE_BLUE_BLOCKS)
    chain = replace(chain, lrc_coords=("D1_D2",))
    with pytest.raises(ValueError, match="crosses correlation blocks"):
        Bath((chain,), correlation_blocks=METHYLENE_BLUE_BLOCKS)
    assert Bath((chain,), correlation_blocks=(METHYLENE_BLUE.coords,)).chains == (chain,)


@pytest.mark.parametrize("chains", [(), (ChainCoeffs("new_coord", [0.1], [0.02], temp_K=0.0),)])
def test_unrestricted_bath_roundtrip_without_coord_registry(tmp_path, chains):
    bath = Bath(chains)
    loaded = load_bath(save_bath(bath, tmp_path / "coeffs.h5"))
    assert not hasattr(loaded, "coords")
    assert loaded.correlation_blocks == ()
    assert loaded.temp_K == bath.temp_K
    assert loaded.gauge == bath.gauge
    assert tuple(chain.anchor for chain in loaded.chains) == tuple(chain.anchor for chain in chains)


def test_loader_rejects_mixed_chain_temperatures(tmp_path):
    path = save_bath(methylene_blue_coeffs(), tmp_path / "mixed.h5")
    with h5py.File(path, "a") as handle:
        handle["chains/D2/temp_K"][()] = 300.0
    with pytest.raises(ValueError, match="same mapping temperature"):
        load_bath(path)


@pytest.mark.parametrize("gauge, message", [("cholesky_lower", "same mapping gauge"), ("diagonal", "gauge must be one of")])
def test_loader_rejects_mixed_or_invalid_chain_gauges(tmp_path, gauge, message):
    path = save_bath(methylene_blue_coeffs(), tmp_path / "mixed.h5")
    with h5py.File(path, "a") as handle:
        handle["chains/D2/gauge"][()] = gauge
    with pytest.raises(ValueError, match=message):
        load_bath(path)


def test_empty_bath_has_no_temperature_to_check(tmp_path):
    path = save_bath(Bath(()), tmp_path / "empty.h5")
    loaded = load_bath(path, temp_K=300.0)
    assert loaded.temp_K is None
    assert loaded.gauge is None
    with pytest.raises(ValueError):
        load_bath(path, temp_K=float("nan"))
