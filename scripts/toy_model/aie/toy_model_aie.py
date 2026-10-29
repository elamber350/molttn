#!/usr/bin/env python3

from pathlib import Path

from chain_mapping import load_bath
from molecular_systems import ChainGrowth, ChiProfile, FockGrowth, TTNConfig, resolve_network, run_lvc_aie
from molecular_systems.lvc.molecules import TOY_MODEL as SYSTEM
from molecular_systems.lvc.molecules import TOY_MODEL_LAYOUTS as LAYOUTS
from treetn.networks import plot_tree


def main():
    # Load bath
    directory = Path(__file__).resolve().parent
    bath_path = directory.parent / "bath" / "output" / "bath.hdf5"
    output_dir = Path("output")
    temp_K = 300.0
    bath = load_bath(bath_path, temp_K=temp_K)
    output_dir.mkdir(parents=True, exist_ok=True)

    # TTN ansatz params.
    ttn_config = TTNConfig(
        router_layout=LAYOUTS["s1s2_renormalized"],
        router_chi=2,
        router_chi_by_router={},
        chain_max_len_by_coord={coord: 4 for coord in SYSTEM.coords},
        fock_dim_prof=(4, 4),
        fock_dim_prof_by_coord={},
        chi_prof=ChiProfile(chi_max=2, chi_min=2, center=0.0, sharpness=3.0),
        chi_prof_by_coord={},
    )
    chain_growth = ChainGrowth(init_len=2, lrc_prof_cap_frac=0.999, thresh=1e-4, offset=1, step=4)
    fock_growth = FockGrowth(thresh=1e-12, offset=3, step=4)
    plot_tree(resolve_network(SYSTEM, bath, ttn_config=ttn_config).topology, output_dir / "treelayout.png")


    # Run absorption, imaginary-time relaxation, then emission, or resume from a .h5 file
    resume_path = None
    resume_mode = "absorption"
    evolve_times_by_mode = {
        "absorption": (0.0, 10.0, 20.0),
        "imaginary": (0.0, 20.0, 40.0),
        "emission": (0.0, 10.0, 20.0),
    }
    schmidt_times_by_mode = {mode: times[1::10] for mode, times in evolve_times_by_mode.items()}
    ckpt_times_by_mode = {}
    ckpt_overwrite_by_mode = {}
    write_times_by_mode = {}
    pulse = None
    run_lvc_aie(
        SYSTEM, ttn_config=ttn_config, chain_growth=chain_growth, fock_growth=fock_growth,
        bath_path=bath_path, temp_K=temp_K, evolve_times_by_mode=evolve_times_by_mode, schmidt_times_by_mode=schmidt_times_by_mode, pulse=pulse,
        resume_path=resume_path, resume_mode=resume_mode, ckpt_times_by_mode=ckpt_times_by_mode, ckpt_overwrite_by_mode=ckpt_overwrite_by_mode, write_times_by_mode=write_times_by_mode, output_dir=output_dir, backend="cupy",
    )


if __name__ == "__main__":
    main()
