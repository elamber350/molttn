#!/usr/bin/env python3

from pathlib import Path

from chain_mapping import BathConfig, generate_bath, load_sd_mat
from molecular_systems import best_cholesky_blocks

# Coordinate and block order set the Cholesky factor order.
COORDS = ("Qx", "Qy", "Bx", "By", "Qx_Qy", "Qx_Bx", "Qx_By", "Qy_Bx", "Qy_By", "Bx_By")
# D2h: only same irrep (Ag or B1g) coordinates correlate
BLOCKS = (("Qx", "Qy", "Bx", "By", "Qx_Bx", "Qy_By"), ("Qx_Qy", "Bx_By", "Qx_By", "Qy_Bx"))

# Chain sizing the Cholesky order is optimized for. It is saved in the bath metadata, and the AIE script reads it from there.
CHAIN_SIZING = {"init_len": 8, "lrc_tail_tol": 1e-2, "chain_max_len_by_coord": {}}
# True: search for the cheapest Cholesky order within each block. False: factor in the BLOCKS order as written.
OPTIMIZE_ORDER = True


def main():
    directory = Path(__file__).resolve().parent
    sd_mat = load_sd_mat(directory / "sd_mat.h5").in_order(COORDS) # every coordinate needs an auto SD (omitted cross SDs are zero)
    therm_freq_window_cm1_by_coord = {
        "Qx": (-800.0, 3000.0), "Qy": (-800.0, 2500.0), "Bx": (-800.0, 2300.0), "By": (-800.0, 2000.0),
        "Qx_Qy": (-700.0, 2800.0), "Qx_Bx": (-1100.0, 2000.0), "Qx_By": (-400.0, 2000.0),
        "Qy_Bx": (-500.0, 2000.0), "Qy_By": (-500.0, 2000.0), "Bx_By": (-600.0, 2300.0),
    }
    config = BathConfig(n_coeffs=500, temp_K=300.0, gauge="cholesky", therm_freq_window_cm1_by_coord=therm_freq_window_cm1_by_coord)
    blocks = best_cholesky_blocks(sd_mat, config, correlation_blocks=BLOCKS, **CHAIN_SIZING) if OPTIMIZE_ORDER else BLOCKS
    generate_bath(sd_mat, config, output_dir=directory / "output", correlation_blocks=blocks, extra_metadata={"chain_sizing": CHAIN_SIZING})


if __name__ == "__main__":
    main()
