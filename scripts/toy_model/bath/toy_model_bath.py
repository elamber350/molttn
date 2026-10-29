#!/usr/bin/env python3

from pathlib import Path

from chain_mapping import BathConfig, generate_bath, load_sd_mat
from molecular_systems.lvc.molecules import TOY_MODEL as SYSTEM
from molecular_systems.lvc.molecules import TOY_MODEL_BLOCKS as BLOCKS


def main():
    directory = Path(__file__).resolve().parent
    sd_mat = load_sd_mat(directory.parent / "sds" / "sd_mat.h5").in_order(SYSTEM.coords) # every coordinate needs an auto SD (omitted cross SDs are zero)
    therm_freq_window_cm1_by_coord = dict.fromkeys(SYSTEM.coords, (None, None))
    config = BathConfig(n_coeffs=80, temp_K=300.0, gauge="cholesky_lower", therm_freq_window_cm1_by_coord=therm_freq_window_cm1_by_coord)
    generate_bath(sd_mat, config, output_dir=directory / "output", correlation_blocks=BLOCKS)


if __name__ == "__main__":
    main()
