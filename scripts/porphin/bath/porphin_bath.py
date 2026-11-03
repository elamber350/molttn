#!/usr/bin/env python3

from pathlib import Path

from chain_mapping import BathConfig, generate_bath, load_sd_mat

# Coordinate and block order set the Cholesky factor order; this order reproduces the bath of the molttn_aie/abs16k runs.
COORDS = ("Qy", "Qx", "By", "Bx", "Qx_Qy", "Qy_By", "Qy_Bx", "Qx_By", "Qx_Bx", "Bx_By")
# D2h: only same irrep (Ag or B1g) coordinates correlate
BLOCKS = (("Qy", "Qx", "By", "Bx", "Qy_By", "Qx_Bx"), ("Qx_Qy", "Bx_By", "Qy_Bx", "Qx_By"))


def main():
    directory = Path(__file__).resolve().parent
    sd_mat = load_sd_mat(directory / "sd_mat.h5").in_order(COORDS) # every coordinate needs an auto SD (omitted cross SDs are zero)
    therm_freq_window_cm1_by_coord = {
        "Qx": (-800.0, 3000.0), "Qy": (-800.0, 2500.0), "Bx": (-800.0, 2300.0), "By": (-800.0, 2000.0),
        "Qx_Qy": (-700.0, 2800.0), "Qx_Bx": (-1100.0, 2000.0), "Qx_By": (-400.0, 2000.0),
        "Qy_Bx": (-500.0, 2000.0), "Qy_By": (-500.0, 2000.0), "Bx_By": (-600.0, 2300.0),
    }
    config = BathConfig(n_coeffs=500, temp_K=300.0, gauge="cholesky_lower", therm_freq_window_cm1_by_coord=therm_freq_window_cm1_by_coord)
    generate_bath(sd_mat, config, output_dir=directory / "output", correlation_blocks=BLOCKS)


if __name__ == "__main__":
    main()
