import math

from ..shared.constants import EV_TO_CM1, HARTREE_TO_CM1
from .core import SD, SDMatrix

LOW_FREQUENCY_CUTOFF_CM1 = 400.0


def _print_pair(coord: str, raw: str, therm: str) -> None:
    """Print formatted raw and thermalized values in one aligned row."""
    print(f"{coord} raw: {raw}".ljust(40) + f"{coord} thermalized: {therm}")


def _ratio_string(full: float, windowed: float) -> str:
    """Format a windowed-to-full ratio as a percentage."""
    if not math.isfinite(full) or not math.isfinite(windowed) or full == 0.0:
        return "N/A"
    return f"{100.0 * windowed / full:.4g}%"


def print_reorg_diagnostics(sd_mat: SDMatrix, *, freqs, full_therm_sds, windows, temp_K: float) -> None:
    """Print diagonal reorganization and band diagnostics; windows are resolved cm^-1 bounds.

    Thermal frequencies and the full thermal matrix are in Hartree, before windowing.
    """
    vals = {}
    for i, coord in enumerate(sd_mat.coords):
        raw = SD(sd_mat.freqs, sd_mat.vals[i, i])
        therm = SD(freqs, full_therm_sds[i, i], temp_K=temp_K)
        low, high = windows[coord]
        windowed = therm.window(lower_cm1=low, upper_cm1=high)
        vals[coord] = {
            "band_center": windowed.band_center_cm1(),
            "quarter_bandwidth": windowed.quarter_bandwidth_cm1(),
            "raw_full": raw.reorg_energy_cm1(),
            "therm_full": therm.reorg_energy_cm1(),
            "raw_windowed": raw.reorg_energy_cm1(lower_cm1=low, upper_cm1=high),
            "therm_windowed": therm.reorg_energy_cm1(lower_cm1=low, upper_cm1=high),
            "raw_low_freq": raw.reorg_energy_cm1(lower_cm1=low, upper_cm1=min(high, LOW_FREQUENCY_CUTOFF_CM1)),
            "therm_low_freq": therm.reorg_energy_cm1(lower_cm1=max(low, -LOW_FREQUENCY_CUTOFF_CM1), upper_cm1=min(high, LOW_FREQUENCY_CUTOFF_CM1)),
        }
    width = max(len(coord) for coord in vals)
    print("Reorg energies (eV) over bounds:")
    for coord, stage in vals.items():
        _print_pair(coord.ljust(width), f"{stage['raw_windowed'] / EV_TO_CM1:.6g} eV", f"{stage['therm_windowed'] / EV_TO_CM1:.6g} eV")
    print(f"Low-freq reorg energies ({LOW_FREQUENCY_CUTOFF_CM1:.0f} cm^-1):")
    for coord, stage in vals.items():
        _print_pair(coord.ljust(width), f"{stage['raw_low_freq'] / EV_TO_CM1:.6g} eV", f"{stage['therm_low_freq'] / EV_TO_CM1:.6g} eV")
    print("Percentage of full-range reorg energy captured by current bounds:")
    for coord, stage in vals.items():
        _print_pair(coord.ljust(width), _ratio_string(stage["raw_full"], stage["raw_windowed"]), _ratio_string(stage["therm_full"], stage["therm_windowed"]))
    for coord, (low, high) in windows.items():
        active = freqs[(freqs >= low / HARTREE_TO_CM1) & (freqs <= high / HARTREE_TO_CM1)] * HARTREE_TO_CM1
        span = f"({active[0]:.6f}, {active[-1]:.6f})" if len(active) else "(empty)"
        print(f"{coord.ljust(width)} freq range: {span} cm^-1")
    for coord, stage in vals.items():
        print(f"  {coord} Omega (cm^-1): {stage['band_center']:.6g}    K (cm^-1): {stage['quarter_bandwidth']:.6g}")
