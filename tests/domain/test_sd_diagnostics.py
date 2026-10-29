import numpy as np
import pytest

from chain_mapping.shared.constants import EV_TO_CM1, HARTREE_TO_CM1
from chain_mapping.spectral_densities import SDMatrix
from chain_mapping.spectral_densities.diagnostics import _ratio_string, print_reorg_diagnostics


@pytest.mark.parametrize(
    "full, windowed, expected",
    [(10, 0, "0%"), (10, 5, "50%"), (0, 0, "N/A"), (0, 1, "N/A"), (np.nan, 1, "N/A"), (1, np.nan, "N/A"), (np.inf, 1, "N/A")],
)
def test_window_fraction_checks_the_denominator(full, windowed, expected):
    assert _ratio_string(full, windowed) == expected


@pytest.mark.parametrize(
    "window, raw, thermal, raw_low, thermal_low, raw_percent, thermal_percent, span, center, quarter_width",
    [
        ((-350, 350), 400, 1200, 400, 1200, "66.67%", "75%", "(-300.000000, 300.000000)", 0, 150),
        ((250, 450), 200, 200, 200, 200, "33.33%", "12.5%", "(300.000000, 400.000000)", 350, 25),
        ((-450, -250), np.nan, 200, np.nan, 200, "N/A", "12.5%", "(-400.000000, -300.000000)", -350, 25),
        ((500, 600), np.nan, np.nan, np.nan, np.nan, "N/A", "N/A", "(empty)", 0, 0),
    ],
)
def test_report_integrates_only_the_window_and_its_low_frequency_overlap(
    window, raw, thermal, raw_low, thermal_low, raw_percent, thermal_percent, span, center, quarter_width, capsys,
):
    # J / (pi * abs(omega)) = 2: each integral is twice the selected span in cm^-1.
    freqs = np.arange(5) * 100.0 / HARTREE_TO_CM1
    sd_mat = SDMatrix(freqs, (2 * np.pi * freqs)[None, None, :], ("mode",))
    therm_freqs = np.concatenate((-freqs[:0:-1], freqs))
    therm_vals = (2 * np.pi * np.abs(therm_freqs))[None, None, :]
    print_reorg_diagnostics(sd_mat, freqs=therm_freqs, full_therm_sds=therm_vals, windows={"mode": window}, temp_K=300.0)
    rows = capsys.readouterr().out.splitlines()
    assert rows[0] == "Reorg energies (eV) over bounds:"
    assert rows[2] == "Low-freq reorg energies (400 cm^-1):"
    for row, expected_raw, expected_thermal in [(rows[1], raw, thermal), (rows[3], raw_low, thermal_low)]:
        assert " ".join(row.split()) == f"mode raw: {expected_raw / EV_TO_CM1:.6g} eV mode thermalized: {expected_thermal / EV_TO_CM1:.6g} eV"
    assert " ".join(rows[5].split()) == f"mode raw: {raw_percent} mode thermalized: {thermal_percent}"
    assert rows[6] == f"mode freq range: {span} cm^-1"
    assert rows[7] == f"  mode Omega (cm^-1): {center:.6g}    K (cm^-1): {quarter_width:.6g}"
