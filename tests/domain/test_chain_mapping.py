from __future__ import annotations

from dataclasses import replace
from itertools import permutations
from pathlib import Path

import h5py
import numpy as np
import pytest
from _molecules import METHYLENE_BLUE, METHYLENE_BLUE_BLOCKS, PORPHIN_BLOCKS
from _sd_inputs import methylene_blue_sds
from _system_helpers import methylene_blue_coeffs

from chain_mapping import SD, Bath, BathConfig, ChainCoeffs, SDMatrix, generate_bath, load_bath, load_sd_mat, save_bath
from chain_mapping.chain_coeffs import build_chain, eigvals_to_jacobi
from chain_mapping.chain_coeffs.correlated import factor_sd_matrix
from chain_mapping.shared.constants import HARTREE_TO_CM1
from chain_mapping.spectral_densities.core import bose_occupation, therm_freqs
from molecular_systems import best_cholesky_blocks
from molecular_systems.bath_chains.adaptive import coupling_totals, lrc_prof_len

D1, D2, COUP = METHYLENE_BLUE.coords


def _cm1(hartree: float) -> float:
    return hartree * HARTREE_TO_CM1


@pytest.mark.parametrize("count", [5, 19])
def test_jacobi_reconstructs_nodes_and_weights(count: int) -> None:
    rng = np.random.default_rng(923)
    freqs = np.sort(rng.uniform(-0.01, 0.03, count))
    weights = rng.uniform(1e-7, 1e-5, count)
    diagonal, offdiag = eigvals_to_jacobi(freqs, weights, n_coeffs=count)
    matrix = np.diag(diagonal) + np.diag(offdiag, 1) + np.diag(offdiag, -1)
    eigenvals, eigenvectors = np.linalg.eigh(matrix)
    np.testing.assert_allclose(eigenvals, freqs, atol=2e-16, rtol=1e-12)
    np.testing.assert_allclose(eigenvectors[0] ** 2 * sum(weights), weights, atol=1e-17, rtol=1e-10)
    short_diag, short_off = eigvals_to_jacobi(freqs, weights, n_coeffs=3)
    np.testing.assert_allclose(short_diag, diagonal[:3], atol=1e-16)
    np.testing.assert_allclose(short_off, offdiag[:2], atol=1e-16)


def test_linear_cross_measure_terminates_at_second_site() -> None:
    freqs = np.linspace(0.001, 0.006, 6)
    weights = np.array([1, 2, 3, 2, 1, 4]) * 1e-6
    chain = build_chain(freqs, weights, n_coeffs=6, anchor="D1", lrc_coords=("D2",), coupled_weights_channels=(weights * freqs,), temp_K=0.0)
    expected = chain.nnc_prof[0] * np.concatenate(([chain.ose_prof[0], chain.nnc_prof[1]], np.zeros(4)))
    np.testing.assert_allclose(chain.lrc_profs[0], expected, atol=1e-18)


def test_batched_factorization_handles_mixed_ranks_and_scales() -> None:
    rng = np.random.default_rng(927)
    lower = np.moveaxis(np.tril(rng.normal(size=(12, 4, 4))), 0, -1).copy()
    lower[np.arange(4), np.arange(4)] = np.abs(lower[np.arange(4), np.arange(4)]) + 0.5
    lower[:, :, 0] = 0.0
    lower[:, 1, 1] = 0.0
    lower[:, 0, 2] = 0.0
    lower *= np.geomspace(1e-10, 1e5, lower.shape[-1])
    sd_matrix = np.pi * np.einsum("ikf,jkf->ijf", lower, lower)
    actual = factor_sd_matrix(sd_matrix)
    np.testing.assert_allclose(actual, lower, rtol=1e-12, atol=1e-20)
    individual = np.concatenate([factor_sd_matrix(sd_matrix[:, :, f : f + 1]) for f in range(sd_matrix.shape[-1])], axis=-1)
    np.testing.assert_allclose(actual, individual, rtol=1e-13, atol=1e-20)


def test_therm_freqs_and_bose_occupation() -> None:
    positive = np.array([0.001, 0.002])
    freqs, _, factor = therm_freqs(positive, 0.0)
    np.testing.assert_array_equal(freqs, positive)
    np.testing.assert_array_equal(factor, [1.0, 1.0])

    freqs, idx, factor = therm_freqs(positive, 300.0)
    occ = bose_occupation(positive, 300.0)
    np.testing.assert_array_equal(freqs, [-0.002, -0.001, 0.001, 0.002])
    np.testing.assert_array_equal(idx, [1, 0, 0, 1])
    np.testing.assert_allclose(factor, [occ[1], occ[0], 1 + occ[0], 1 + occ[1]])
    np.testing.assert_allclose(occ, 1 / np.expm1(positive / (3.1668115634555576e-6 * 300.0)))

    freqs0, idx0, factor0 = therm_freqs(np.concatenate(([0.0], positive)), 300.0)
    np.testing.assert_array_equal(freqs0, [-0.002, -0.001, 0.0, 0.001, 0.002])
    np.testing.assert_array_equal(idx0, [2, 1, 1, 1, 2])
    np.testing.assert_allclose(factor0[2], (factor0[1] + factor0[3]) / 2)


def test_build_chain_channels_and_gauges() -> None:
    freqs = np.array([0.2, 0.5, 0.8, 1.0])
    weights = np.array([0.4, 0.3, 0.2, 0.1])
    for gauge in ("cholesky", "symmetric"):
        plain = build_chain(freqs, weights, n_coeffs=3, anchor="D1", temp_K=300.0, gauge=gauge)
        coupled = build_chain(freqs, weights, n_coeffs=3, anchor="D1", lrc_coords=("D2", "D1_D2"), coupled_weights_channels=(weights, np.zeros_like(weights)), temp_K=300.0, gauge=gauge)
        assert coupled.gauge == gauge and coupled.temp_K == 300.0 and coupled.n_lrc_profs == 2
        assert max(plain.adj_poly_overlaps) < 1e-12
        np.testing.assert_allclose(coupled.ose_prof, plain.ose_prof)
        np.testing.assert_allclose(coupled.lrc_profs[0], [coupled.nnc_prof[0], 0.0, 0.0], atol=1e-14)
        np.testing.assert_array_equal(coupled.lrc_profs[1], np.zeros(3))


def test_bath_derived_properties_and_validation() -> None:
    chain = ChainCoeffs("D1", [0.1], [0.02], temp_K=300, gauge=" SYMMETRIC ")
    other = replace(chain, anchor="D2")
    bath = Bath((chain, other))
    assert bath.temp_K == 300.0 and bath.gauge == "symmetric"
    assert Bath(()).temp_K is None and Bath(()).gauge is None

    with pytest.raises(ValueError, match="same mapping temperature"):
        Bath((chain, replace(other, temp_K=0.0)))
    with pytest.raises(ValueError, match="same mapping gauge"):
        Bath((chain, replace(other, gauge="cholesky")))
    with pytest.raises(ValueError, match="anchors must be unique"):
        Bath((chain, chain))
    with pytest.raises(ValueError, match="equal, nonzero lengths"):
        ChainCoeffs("D1", ose_prof=[1.0], nnc_prof=[], temp_K=0.0)
    with pytest.raises(ValueError, match="crosses correlation blocks"):
        Bath((ChainCoeffs("D1", [0.1], [0.01], ([0.02],), lrc_coords=("D1_D2",), temp_K=0.0),), correlation_blocks=METHYLENE_BLUE_BLOCKS)


@pytest.mark.integration
def test_generate_bath_windows_eliminate_disjoint_cross_channels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chain_mapping.spectral_densities import plotting

    captured = {}
    monkeypatch.setattr(plotting, "plot_sds", lambda sd_mat, **kwargs: captured.update(kwargs))
    config = BathConfig(
        n_coeffs=3,
        temp_K=0.0,
        therm_freq_window_cm1_by_coord={D1: (_cm1(0.002), _cm1(0.003)), D2: (_cm1(0.0005), _cm1(0.0015)), COUP: (_cm1(0.0015), _cm1(0.0025))},
    )
    result = generate_bath(methylene_blue_sds(), config, output_dir=tmp_path, correlation_blocks=METHYLENE_BLUE_BLOCKS)
    freqs, therm_sds, windows = captured["freqs"], captured["therm_sds"], captured["windows"]
    for i, coord in enumerate(METHYLENE_BLUE.coords):
        inside = (freqs >= windows[coord][0] / HARTREE_TO_CM1) & (freqs <= windows[coord][1] / HARTREE_TO_CM1)
        assert np.all(therm_sds[i, i, ~inside] == 0) and np.all(therm_sds[i, i, inside] > 0)
    assert not np.any(therm_sds[0, 1]) and all(not record.lrc_coords for record in result.chains)

    # Thermalized common window crops both positive and negative frequencies.
    captured.clear()
    generate_bath(
        methylene_blue_sds(),
        BathConfig(n_coeffs=3, temp_K=300.0, therm_freq_window_cm1_by_coord=dict.fromkeys(METHYLENE_BLUE.coords, (-_cm1(0.002), _cm1(0.002)))),
        output_dir=tmp_path,
        correlation_blocks=METHYLENE_BLUE_BLOCKS,
    )
    outside = (captured["freqs"] < -0.002) | (captured["freqs"] > 0.002)
    assert np.any(outside) and not np.any(captured["therm_sds"][:, :, outside])


@pytest.mark.integration
def test_generate_bath_gauges_saving_plotting_and_guards(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    sd_mat = methylene_blue_sds().add(D1, SD.from_spec(methylene_blue_sds().freqs, shape="debye", cutoff_cm1=30, huang_rhys=0.0001))
    out = tmp_path / "out"
    config = BathConfig(therm_freq_window_cm1_by_coord={}, n_coeffs=3, temp_K=300.0, gauge="cholesky")

    in_mem = generate_bath(sd_mat, config, correlation_blocks=((D2, D1), (COUP,)), output_dir=None, plot=True, export_sds=True)
    assert not out.exists()

    saved = generate_bath(sd_mat, config, correlation_blocks=((D2, D1), (COUP,)), output_dir=out, plot=True, export_sds=True, extra_metadata={"note": "ok"})
    loaded = load_bath(out / "bath.hdf5", temp_K=300.0)
    assert {r.anchor: r.lrc_coords for r in saved.chains} == {D1: (), D2: (D1,), COUP: ()}
    assert loaded.metadata["factor_order"] == [D2, D1, COUP]
    assert loaded.metadata["note"] == "ok"
    assert {p.name for p in out.iterdir()} == {"bath.hdf5", "sd_mat.h5", "sd_plot.png", "chain_params.png"}
    np.testing.assert_array_equal(load_sd_mat(out / "sd_mat.h5").vals, sd_mat.vals)
    for a, b in zip(in_mem.chains, loaded.chains, strict=True):
        np.testing.assert_array_equal(a.ose_prof, b.ose_prof)
        np.testing.assert_array_equal(a.nnc_prof, b.nnc_prof)
        np.testing.assert_array_equal(a.lrc_profs, b.lrc_profs)

    sym = generate_bath(sd_mat, replace(config, gauge="symmetric"), correlation_blocks=METHYLENE_BLUE_BLOCKS, output_dir=None)
    assert {r.anchor: r.lrc_coords for r in sym.chains} == {D1: (D2,), D2: (D1,), COUP: ()}

    with pytest.raises(FileExistsError):
        generate_bath(sd_mat, config, correlation_blocks=METHYLENE_BLUE_BLOCKS, output_dir=out, overwrite=False, plot=False)
    with pytest.raises(ValueError, match="has no chain"):
        generate_bath(methylene_blue_sds((1.0, 0.0, 0.0, 0.0)), config, correlation_blocks=METHYLENE_BLUE_BLOCKS, output_dir=None)
    with pytest.raises(ValueError, match="factor_order"):
        generate_bath(sd_mat, config, correlation_blocks=METHYLENE_BLUE_BLOCKS, output_dir=None, extra_metadata={"factor_order": []})


def test_bath_hdf5_roundtrip_and_load_validation(tmp_path: Path) -> None:
    porphin_bath = Bath(
        (ChainCoeffs("Qx", [0.01, 0.02], [0.003, 0.004], ([0.001, -0.002],), lrc_coords=("Qy",), temp_K=300.0),),
        metadata={"note": "x"},
        correlation_blocks=PORPHIN_BLOCKS,
    )
    for name, bath in (("mb", methylene_blue_coeffs(chain_len=3)), ("porphin", porphin_bath), ("empty", Bath(()))):
        path = save_bath(bath, tmp_path / f"{name}.h5")
        loaded = load_bath(path, temp_K=bath.temp_K)
        assert (loaded.correlation_blocks, loaded.gauge, loaded.temp_K, loaded.metadata) == (bath.correlation_blocks, bath.gauge, bath.temp_K, bath.metadata)
        for saved, orig in zip(loaded.chains, bath.chains, strict=True):
            assert (saved.anchor, saved.lrc_coords) == (orig.anchor, orig.lrc_coords)
            np.testing.assert_array_equal(saved.ose_prof, orig.ose_prof)
            np.testing.assert_array_equal(saved.nnc_prof, orig.nnc_prof)
            np.testing.assert_array_equal(np.asarray(saved.lrc_profs), np.asarray(orig.lrc_profs))

    mb_path = tmp_path / "mb.h5"
    with pytest.raises(FileExistsError):
        save_bath(methylene_blue_coeffs(), mb_path)
    with pytest.raises(ValueError, match="Temperature mismatch"):
        load_bath(mb_path, temp_K=300.0)
    with h5py.File(mb_path, "a") as handle:
        handle["chains/D2/temp_K"][()] = 300.0
    with pytest.raises(ValueError, match="same mapping temperature"):
        load_bath(mb_path)


@pytest.mark.integration
def test_best_cholesky_blocks_matches_brute_force() -> None:
    coords, blocks, n_freqs = ("a", "b", "c", "d"), (("a", "b", "c"), ("d",)), 12
    config = BathConfig(therm_freq_window_cm1_by_coord={}, n_coeffs=n_freqs, temp_K=0.0)
    rng = np.random.default_rng(7)
    freqs, phase = np.linspace(0.001, 0.012, n_freqs), np.linspace(0.0, 1.0, n_freqs)
    factors = np.zeros((4, 4, n_freqs))
    factors[:3, :3] = 0.01 * rng.uniform(0.2, 1.0, (3, 3, 1)) * (1 + 0.8 * np.sin(rng.uniform(1, 6, (3, 3, 1)) * phase))
    factors[3, 3] = 0.01
    sd_mat = SDMatrix(freqs, np.pi * np.einsum("ikf,jkf->ijf", factors, factors), coords)

    def _cost(order_blocks, caps):
        chains = generate_bath(sd_mat, config, correlation_blocks=order_blocks, output_dir=None).chains
        chains = tuple(ch.truncate(min(len(ch.ose_prof), caps.get(ch.anchor, caps.get("*", len(ch.ose_prof))))) for ch in chains)
        totals = coupling_totals(chains)
        lengths = [max([1, *(lrc_prof_len(p, totals[c], 1e-3) for c, p in zip(ch.lrc_coords, ch.lrc_profs))]) for ch in chains]
        return sum(min(length, len(ch.ose_prof)) * (4 + ch.n_lrc_profs) for length, ch in zip(lengths, chains))

    for caps in ({}, {"*": 4, "a": 3}):
        best = best_cholesky_blocks(sd_mat, config, correlation_blocks=blocks, lrc_tail_tol=1e-3, init_len=1, chain_max_len_by_coord=caps)
        assert sorted(best[0]) == sorted(blocks[0]) and best[1] == ("d",)
        costs = [_cost((order, ("d",)), caps) for order in permutations(blocks[0])]
        assert _cost(best, caps) == min(costs) < max(costs)

    assert best_cholesky_blocks(sd_mat, config, correlation_blocks=blocks, lrc_tail_tol=None, init_len=1, chain_max_len_by_coord={"*": 4}) == blocks
    with pytest.raises(ValueError, match="cholesky gauge"):
        best_cholesky_blocks(sd_mat, replace(config, gauge="symmetric"), correlation_blocks=blocks, lrc_tail_tol=1e-3, init_len=1)
