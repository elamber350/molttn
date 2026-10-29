from __future__ import annotations

import subprocess
import sys
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

from chain_mapping.chain_coeffs import Bath, ChainCoeffs, build_chain

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
IMPORT_PATH = str(SRC_ROOT)


def test_batched_factorization_handles_mixed_ranks_and_scales():
    import numpy as np

    from chain_mapping.chain_coeffs.correlated import factor_sd_matrix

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
    individual = np.concatenate([factor_sd_matrix(sd_matrix[:, :, f:f + 1]) for f in range(sd_matrix.shape[-1])], axis=-1)
    np.testing.assert_allclose(actual, individual, rtol=1e-13, atol=1e-20)


@pytest.mark.parametrize("n_channels", [0, 1, 2])
@pytest.mark.parametrize("gauge", ["cholesky_lower", "cholesky_upper", "symmetric"])
def test_chain_channel_count_and_generation(n_channels: int, gauge: str, capsys) -> None:
    import numpy as np

    freqs = np.array([0.2, 0.5, 0.8, 1.0])
    weights = np.array([0.4, 0.3, 0.2, 0.1])
    coupled = (weights, np.zeros_like(weights))[:n_channels]
    lrc_coords = ("D2", "D1_D2")[:n_channels]
    chain = build_chain(freqs, weights, n_coeffs=3, anchor="D1", lrc_coords=lrc_coords, coupled_weights_channels=coupled, temp_K=300.0, gauge=gauge)
    plain = build_chain(freqs, weights, n_coeffs=3, anchor="D1", temp_K=300.0, gauge=gauge)
    assert isinstance(chain, ChainCoeffs)
    assert chain.temp_K == plain.temp_K == 300.0
    assert chain.gauge == plain.gauge == gauge
    assert chain.anchor == "D1"
    assert chain.lrc_coords == lrc_coords
    assert chain.n_lrc_profs == n_channels
    np.testing.assert_allclose(chain.ose_prof, plain.ose_prof)
    np.testing.assert_allclose(chain.nnc_prof, plain.nnc_prof)
    assert len(plain.adj_poly_overlaps) == 2
    assert max(plain.adj_poly_overlaps) < 1e-12
    np.testing.assert_allclose(chain.adj_poly_overlaps, plain.adj_poly_overlaps)
    idx = int(np.argmax(chain.adj_poly_overlaps))
    assert capsys.readouterr().out.count(
        f"D1: max adjacent-polynomial overlap = "
        f"{chain.adj_poly_overlaps[idx]:.3e} (degrees {idx}, {idx + 1})"
    ) == 2
    if n_channels:
        # The anchor measure projects only onto the constant polynomial.
        np.testing.assert_allclose(chain.lrc_profs[0], [chain.nnc_prof[0], 0.0, 0.0], atol=1e-14)
    if n_channels == 2:
        np.testing.assert_array_equal(chain.lrc_profs[1], np.zeros(3))


def test_chain_validates_coefficient_lengths() -> None:
    with pytest.raises(ValueError, match="equal, nonzero lengths"):
        ChainCoeffs("D1", ose_prof=[1.0], nnc_prof=[], temp_K=0.0)
    with pytest.raises(ValueError, match="one coefficient per chain site"):
        ChainCoeffs("D1", ose_prof=[1.0], nnc_prof=[0.2], lrc_profs=([0.3, 0.4],), lrc_coords=("D2",), temp_K=0.0)


@pytest.mark.parametrize("overrides, message", [
    ({"anchor": "bad/label"}, "Anchor and coupled coordinates"),
    ({"lrc_coords": ("D1",), "lrc_profs": ([0.0],)}, "unique and exclude"),
    ({"lrc_coords": ("D2", "D2"), "lrc_profs": ([0.0], [0.0])}, "unique and exclude"),
    ({"lrc_profs": ([0.0],)}, "exactly one coupled coordinate"),
    ({"ose_prof": [float("nan")]}, "finite values"),
    ({"nnc_prof": [0.2j]}, "must be real"),
    ({"ose_prof": [[1.0]], "nnc_prof": [[0.2]]}, "ose_prof must be 1-dimensional"),
    ({"temp_K": -1}, "must be >= 0"),
    ({"gauge": "diagonal"}, "gauge must be one of"),
    *[({"temp_K": value}, "must be finite") for value in (float("nan"), float("inf"))],
])
def test_bath_chain_preserves_label_and_array_validation(overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        ChainCoeffs(**{"anchor": "D1", "ose_prof": [1.0], "nnc_prof": [0.2], "temp_K": 0.0, **overrides})


def test_bath_temperature_is_derived_and_mixed_temperatures_are_rejected():
    chain = ChainCoeffs("D1", [0.1], [0.02], temp_K=300)
    other = replace(chain, anchor="D2")
    bath = Bath((chain, other))
    assert bath.temp_K == chain.temp_K == other.temp_K == 300.0
    assert "temp_K" not in {entry.name for entry in fields(bath)}
    assert replace(bath, chains=(replace(chain, temp_K=0.0),)).temp_K == 0.0
    assert Bath(()).temp_K is None
    with pytest.raises(ValueError, match="same mapping temperature"):
        Bath((chain, replace(other, temp_K=0.0)))


def test_chain_requires_mapping_temperature():
    with pytest.raises(TypeError, match="temp_K"):
        ChainCoeffs("D1", [0.1], [0.02])


@pytest.mark.parametrize("gauge", ["cholesky_lower", "cholesky_upper", "symmetric"])
def test_bath_gauge_is_derived_and_mixed_gauges_are_rejected(gauge):
    chain = ChainCoeffs("D1", [0.1], [0.02], temp_K=0.0, gauge=f" {gauge.upper()} ")
    other = replace(chain, anchor="D2")
    bath = Bath((chain, other))
    assert bath.gauge == chain.gauge == other.gauge == gauge
    assert "gauge" not in {entry.name for entry in fields(bath)}
    different = "symmetric" if gauge != "symmetric" else "cholesky_lower"
    assert replace(bath, chains=(replace(chain, gauge=different),)).gauge == different
    assert Bath(()).gauge is None
    with pytest.raises(ValueError, match="same mapping gauge"):
        Bath((chain, replace(other, gauge=different)), correlation_blocks=(("D1",), ("D2",)))


@pytest.mark.parametrize("state", ["S_1", "Qx_Qy", "1S", "S-1", "", "S0", "id", "ham"])
def test_system_rejects_invalid_state_names(state):
    from molecular_systems.lvc import ElectronicSystem

    with pytest.raises(ValueError, match="State names"):
        ElectronicSystem(name="test_model", states=(state,), energies=(0.0,), couplings=(), dipoles=(1.0,))


def test_system_coord_names_are_unprefixed():
    from molecular_systems.lvc import ElectronicSystem

    system = ElectronicSystem(name="test_model", states=("S1", "Qx", "Qy"), energies=(0, 0, 0), couplings=(0, 0, 0), dipoles=(1, 1, 1))
    assert system.coords == ("S1", "Qx", "Qy", "S1_Qx", "S1_Qy", "Qx_Qy")


def test_package_apis_are_available() -> None:
    from chain_mapping import chain_coeffs
    from molecular_systems.lvc.molecules import METHYLENE_BLUE, PORPHIN

    assert callable(chain_coeffs.generate_bath)
    assert callable(chain_coeffs.eigvals_to_jacobi)
    assert METHYLENE_BLUE.name == "methylene_blue"
    assert PORPHIN.name == "porphin_D2h"
    assert METHYLENE_BLUE.states == ("D1", "D2")
    assert METHYLENE_BLUE.population_labels == ("S0", "D1", "D2")
    assert PORPHIN.population_labels == ("S0", "Qx", "Qy", "Bx", "By")
    assert METHYLENE_BLUE.coords == ("D1", "D2", "D1_D2")
    assert PORPHIN.coords[4:] == ("Qx_Qy", "Qx_Bx", "Qx_By", "Qy_Bx", "Qy_By", "Bx_By")


@pytest.mark.parametrize(
    "module_name",
    [
        "chain_mapping",
        "chain_mapping.shared",
        "molecular_systems.lvc.system",
    ],
)
def test_package_imports_do_not_load_matplotlib(module_name: str) -> None:
    code = (
        "import importlib, sys\n"
        f"importlib.import_module({module_name!r})\n"
        "print('matplotlib' in sys.modules)\n"
        "print('matplotlib.pyplot' in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env={"PYTHONPATH": IMPORT_PATH},
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.splitlines() == ["False", "False"]


def test_shared_code_does_not_import_concrete_systems() -> None:
    package_root = SRC_ROOT / "chain_mapping"
    # glob() on a missing directory yields nothing, which would make the assertion vacuous.
    assert (package_root / "shared").is_dir(), f"package moved; update this path: {package_root}"
    for path in (package_root / "shared").glob("*.py"):
        assert "systems" not in path.read_text(encoding="utf-8"), path


def test_system_includes_every_excited_state_pair() -> None:
    from molecular_systems.lvc.network import build_elec_ham
    from molecular_systems.lvc.system import ElectronicSystem

    system = ElectronicSystem(name="test", states=("A", "B", "C", "D"), energies=(0, 0, 0, 0), couplings=(1, 2, 3, 4, 5, 6), dipoles=(1, 1, 1, 1))
    assert system.coupling_pairs == ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    np.testing.assert_array_equal(build_elec_ham(system)[1:, 1:], [
        [0, 1, 2, 3], [1, 0, 4, 5], [2, 4, 0, 6], [3, 5, 6, 0],
    ])
