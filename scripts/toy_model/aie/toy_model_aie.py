#!/usr/bin/env python3

from pathlib import Path

from chain_mapping import load_bath
from chain_mapping.shared.constants import HARTREE_TO_EV
from molecular_systems import ChainGrowth, ChiProfile, ElectronicSystem, FockGrowth, RouterLayout, TTNConfig, resolve_network, run_lvc_aie
from treetn.networks import plot_tree


SYSTEM = ElectronicSystem(
    name="toy_model",
    states=("S1", "S2", "S3"),
    energies=tuple(value / HARTREE_TO_EV for value in (2.0, 2.2, 2.4)),
    couplings=(0.0, 0.0, 0.0),
    dipoles=(1.0, 0.7, 0.3),
)


def main():
    backend = "cupy"

    # Load bath
    script_dir = Path(__file__).resolve().parent
    bath_path = script_dir.parent / "bath" / "output" / "bath.hdf5"
    output_dir = Path("output")
    temp_K = 300.0
    bath = load_bath(bath_path, temp_K=temp_K)
    chain_sizing = bath.metadata["chain_sizing"]  # set in the bath script
    output_dir.mkdir(parents=True, exist_ok=True)

    # TTN ansatz params.
    ttn_config = TTNConfig(
        router_layout=RouterLayout({
            "tuning": ({"s1_s2": ("S1", "S2")}, "S3"),
            "coupling": ({"s3": ("S1_S3", "S2_S3")}, "S1_S2"),
        }),
        router_chi_by_router={"*": 2},
        chain_max_len_by_coord=chain_sizing["chain_max_len_by_coord"],
        fock_dim_prof_by_coord={"*": (4, 4)},
        chi_prof_by_coord={"*": ChiProfile(chi_max=2, chi_min=2, center=0.0, sharpness=3.0)},
        obb_len_by_coord={},  # OBB-split sites per chain, e.g. {"*": 60}; {} disables OBB.
        obb_dim_prof_by_coord={},  # OBB dimension caps, e.g. {"*": ((0, 128), (20, 64))} or {"<coord>": ChiProfile(...), "*": 32}.
    )
    chain_growth = ChainGrowth(init_len=chain_sizing["init_len"], lrc_tail_tol=chain_sizing["lrc_tail_tol"], thresh=1e-8, offset=1, step=4)
    fock_growth = FockGrowth(thresh=1e-12, offset=3, step=4)
    plot_tree(resolve_network(SYSTEM, bath, ttn_config=ttn_config).topology, output_dir / "treelayout.png")

    # Run absorption, imaginary-time relaxation, then emission
    pulse = None
    evolve_times_by_mode = {
        "absorption": (0.0, 10.0, 20.0),
        "imaginary": (0.0, 20.0, 40.0),
        "emission": (0.0, 10.0, 20.0),
    }
    schmidt_times_by_mode = {mode: times[1::10] for mode, times in evolve_times_by_mode.items()}
    write_times_by_mode = {mode: times[1::100] for mode, times in evolve_times_by_mode.items()}
    ckpt_times_by_mode = {mode: times[1::100] for mode, times in evolve_times_by_mode.items()}
    ckpt_overwrite_by_mode = {}

    # resume_from = (ckpt_file, mode_to_resume_from)
    resume_from = None

    run_lvc_aie(
        SYSTEM, ttn_config=ttn_config, chain_growth=chain_growth, fock_growth=fock_growth, bath_path=bath_path, temp_K=temp_K, evolve_times_by_mode=evolve_times_by_mode,
        schmidt_times_by_mode=schmidt_times_by_mode, pulse=pulse, resume_from=resume_from, ckpt_times_by_mode=ckpt_times_by_mode,
        ckpt_overwrite_by_mode=ckpt_overwrite_by_mode, write_times_by_mode=write_times_by_mode, output_dir=output_dir, backend=backend,
    )


if __name__ == "__main__":
    main()
