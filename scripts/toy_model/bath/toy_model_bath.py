#!/usr/bin/env python3

from pathlib import Path

from chain_mapping import BathConfig, generate_bath, load_sd_mat
from molecular_systems import best_cholesky_blocks

COORDS = ("S1", "S2", "S3", "S1_S2", "S1_S3", "S2_S3")
BLOCKS = (("S1", "S2", "S3"), ("S1_S2", "S1_S3", "S2_S3"))

# Chain sizing the Cholesky order is optimized for. It is saved in the bath metadata, and the AIE script reads it from there.
CHAIN_SIZING = {"init_len": 2, "lrc_tail_tol": 1e-3, "chain_max_len_by_coord": {"*": 4}}
# True: search for the cheapest Cholesky order within each block. False: factor in the BLOCKS order as written.
OPTIMIZE_ORDER = True


def main():
    directory = Path(__file__).resolve().parent
    sd_mat = load_sd_mat(directory.parent / "sds" / "sd_mat.h5").in_order(COORDS) # every coordinate needs an auto SD (omitted cross SDs are zero)
    therm_freq_window_cm1_by_coord = dict.fromkeys(COORDS, (None, None))
    config = BathConfig(n_coeffs=80, temp_K=300.0, gauge="cholesky", therm_freq_window_cm1_by_coord=therm_freq_window_cm1_by_coord)
    blocks = best_cholesky_blocks(sd_mat, config, correlation_blocks=BLOCKS, **CHAIN_SIZING) if OPTIMIZE_ORDER else BLOCKS
    generate_bath(sd_mat, config, output_dir=directory / "output", correlation_blocks=blocks, extra_metadata={"chain_sizing": CHAIN_SIZING})


if __name__ == "__main__":
    main()
