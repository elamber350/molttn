#!/usr/bin/env python3

from pathlib import Path

from chain_mapping import load_bath
from molecular_systems import ChainGrowth, ChiProfile, ElectronicSystem, FockGrowth, RouterLayout, TTNConfig, resolve_network, run_lvc_aie
from treetn.networks import plot_tree


SYSTEM = ElectronicSystem(
    name="methylene_blue",
    states=("D1", "D2"),
    energies=(0.14837152039509222, 0.15712783413086184),
    couplings=(0.00019190622820434788,),
    dipoles=(0.49521456073613873, 2.1986185563837273),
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
        router_layout=RouterLayout(),
        router_chi_by_router={},
        chain_max_len_by_coord=chain_sizing["chain_max_len_by_coord"],
        fock_dim_prof_by_coord={"*": (5, 4)},
        chi_prof_by_coord={"*": ChiProfile(chi_max=5, chi_min=5, center=0.0, sharpness=3.0)},
        obb_len_by_coord={},  # OBB-split sites per chain, e.g. {"*": 60}; {} disables OBB.
        obb_dim_prof_by_coord={},  # OBB dimension caps, e.g. {"*": ((0, 128), (20, 64))} or {"<coord>": ChiProfile(...), "*": 32}.
    )
    chain_growth = ChainGrowth(init_len=chain_sizing["init_len"], lrc_tail_tol=chain_sizing["lrc_tail_tol"], thresh=1e-8, offset=2, step=4)
    fock_growth = FockGrowth(thresh=1e-12, offset=3, step=4)
    # plot_tree(resolve_network(SYSTEM, bath, ttn_config=ttn_config).topology, output_dir / "treelayout.png")

    # Run absorption, imaginary-time relaxation, then emission
    pulse = None
    evolve_times_by_mode = {"absorption": range(0, 21, 5), "emission": range(0, 41, 10)}
    schmidt_times_by_mode = {mode: times[1::10] for mode, times in evolve_times_by_mode.items()}
    write_times_by_mode = {mode: times[1::100] for mode, times in evolve_times_by_mode.items()}
    ckpt_times_by_mode = {mode: times[1::100] for mode, times in evolve_times_by_mode.items()}
    ckpt_overwrite_by_mode = {"absorption": False, "imaginary": True, "emission": True}

    # resume_from = (ckpt_file, mode_to_resume_from)
    resume_from = None

    run_lvc_aie(
        SYSTEM, ttn_config=ttn_config, chain_growth=chain_growth, fock_growth=fock_growth, bath_path=bath_path, temp_K=temp_K, evolve_times_by_mode=evolve_times_by_mode,
        schmidt_times_by_mode=schmidt_times_by_mode, pulse=pulse, resume_from=resume_from, ckpt_times_by_mode=ckpt_times_by_mode,
        ckpt_overwrite_by_mode=ckpt_overwrite_by_mode, write_times_by_mode=write_times_by_mode, output_dir=output_dir, backend=backend,
    )


if __name__ == "__main__":
    main()
