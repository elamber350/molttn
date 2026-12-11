#!/usr/bin/env python3

from pathlib import Path

from chain_mapping import load_bath
from molecular_systems import ChainGrowth, ChiProfile, ElectronicSystem, FockGrowth, RouterLayout, TTNConfig, resolve_network, run_lvc_aie
from treetn.networks import plot_tree


SYSTEM = ElectronicSystem(
    name="porphin_D2h",
    states=("Qx", "Qy", "Bx", "By"),
    energies=(0.08116255702769205, 0.08816154082945304, 0.12824307200213594, 0.1318684939867692),
    couplings=(1.1070886504439206e-05, -7.284582557052539e-05, 1.7846516413528678e-05, -5.273439980714798e-05, -0.0002694223784822791, -2.613836433350542e-05), # Qx-Qy, Qx-Bx, Qx-By, Qy-Bx, Qy-By, Bx-By
    dipoles=(0.18415585775157872, 0.1989664014787581, 3.0949354810195575, 3.5156335675734494),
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
            "q": ({"q_tuning": ("Qx", "Qy")}, "Qx_Qy"),
            "qb": ({"qb_ag": ("Qx_Bx", "Qy_By")}, {"qb_b1g": ("Qx_By", "Qy_Bx")}),
            "b": ({"b_tuning": ("Bx", "By")}, "Bx_By"),
        }),
        router_chi_by_router={"*": 40},
        chain_max_len_by_coord=chain_sizing["chain_max_len_by_coord"],
        fock_dim_prof_by_coord={"*": (10,)},
        chi_prof_by_coord={"*": ChiProfile(chi_max=40, chi_min=25, center=0.0, sharpness=3)},
        obb_len_by_coord={},  # OBB-split sites per chain, e.g. {"*": 60}; {} disables OBB.
        obb_dim_prof_by_coord={},  # OBB dimension caps, e.g. {"*": ((0, 128), (20, 64))} or {"<coord>": ChiProfile(...), "*": 32}.
    )
    chain_growth = ChainGrowth(init_len=chain_sizing["init_len"], lrc_tail_tol=chain_sizing["lrc_tail_tol"], thresh=1e-8, offset=2, step=4)
    fock_growth = FockGrowth(thresh=1e-12, offset=3, step=4)
    plot_tree(resolve_network(SYSTEM, bath, ttn_config=ttn_config).topology, output_dir / "treelayout.png")

    # Run absorption
    pulse = None
    evolve_times_by_mode = {"absorption": list(range(0,11,2)) + list(range(20, 10001, 10))}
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
