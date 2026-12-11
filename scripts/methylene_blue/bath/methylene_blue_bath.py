#!/usr/bin/env python3

from pathlib import Path

from chain_mapping import BathConfig, generate_bath, load_sd_mat
from molecular_systems import best_cholesky_blocks

COORDS = ("D1", "D2", "D1_D2")
# Interstate coupling bath uncorrelated with tuning baths
BLOCKS = (("D1", "D2"), ("D1_D2",))

# Chain sizing the Cholesky order is optimized for. It is saved in the bath metadata, and the AIE script reads it from there.
CHAIN_SIZING = {"init_len": 5, "lrc_tail_tol": 1e-2, "chain_max_len_by_coord": {"*": 50, "D1_D2": 20}}
# True: search for the cheapest Cholesky order within each block. False: factor in the BLOCKS order as written.
OPTIMIZE_ORDER = True


def main():
    directory = Path(__file__).resolve().parent
    sd_mat = load_sd_mat(directory / "sd_mat.h5").in_order(COORDS) # every coordinate needs an auto SD (omitted cross SDs are zero)
    therm_freq_window_cm1_by_coord = dict.fromkeys(COORDS, (-1000.0, 2500.0))
    config = BathConfig(n_coeffs=800, temp_K=300.0, gauge="cholesky", therm_freq_window_cm1_by_coord=therm_freq_window_cm1_by_coord)
    blocks = best_cholesky_blocks(sd_mat, config, correlation_blocks=BLOCKS, **CHAIN_SIZING) if OPTIMIZE_ORDER else BLOCKS
    generate_bath(sd_mat, config, output_dir=directory / "output", correlation_blocks=blocks, extra_metadata={"chain_sizing": CHAIN_SIZING})


if __name__ == "__main__":
    main()
