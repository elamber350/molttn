from __future__ import annotations

from _system_helpers import D1, D2, C, methylene_blue_coeffs, methylene_blue_config

from molecular_systems import ChiProfile
from molecular_systems.lvc.network import build_initial_tns, build_requested_chi, resolve_network
from treetn import embed_chi
from treetn.networks.embedding import _cap_chi


def test_aie_embedding_chi_are_limited_by_root_and_chain_cut_dims() -> None:
    system, ttn_config = methylene_blue_config(
        chi_prof_by_coord={"*": ChiProfile(chi_max=999, chi_min=999, center=0.0, sharpness=6.0)},
        chain_max_len_by_coord={"D1": 3, "D2": 2, "D1_D2": 2},
        fock_dim_prof_by_coord={"D1": (5, 2), "D2": (4, 3), "D1_D2": (6, 2)},
    )
    bath = methylene_blue_coeffs(chain_len=3)
    tns = build_initial_tns(resolve_network(system, bath, ttn_config=ttn_config))
    requested_chi_by_bond = build_requested_chi(resolve_network(system, bath, ttn_config=ttn_config))

    chi = _cap_chi(tns, requested_chi_by_bond=requested_chi_by_bond)
    assert chi[("system", f"{D1}_0")] == 20
    assert chi[("system", f"{D2}_0")] == 12
    assert chi[("system", f"{C}_0")] == 12
    assert chi[(f"{D1}_0", f"{D1}_1")] == 4
    assert chi[(f"{D1}_1", f"{D1}_2")] == 2

    embedded = embed_chi(tns, requested_chi_by_bond=requested_chi_by_bond)
    assert embedded.site_tensors["system"].shape == (1, 20, 12, 12, 3)
    assert embedded.site_tensors[f"{D1}_0"].shape == (20, 4, 5)
    assert embedded.site_tensors[f"{D1}_1"].shape == (4, 2, 2)
    assert embedded.site_tensors[f"{D1}_2"].shape == (2, 2)


def test_aie_branch_prof_requested_chi_match_expected_embedded_shapes() -> None:
    system, ttn_config = methylene_blue_config(
        chain_len=3,
        chi_prof_by_coord={"*": ChiProfile(chi_max=3, chi_min=2, center=0.0, sharpness=6.0)},
        fock_dim_prof_by_coord={"D1": (3, 3), "D2": (3, 2), "D1_D2": (3, 2)},
    )
    bath = methylene_blue_coeffs(chain_len=3)
    tns = build_initial_tns(resolve_network(system, bath, ttn_config=ttn_config))
    requested_chi_by_bond = build_requested_chi(resolve_network(system, bath, ttn_config=ttn_config))

    assert requested_chi_by_bond[("system", f"{D1}_0")] == 3
    assert requested_chi_by_bond[(f"{D1}_0", f"{D1}_1")] == 3
    assert requested_chi_by_bond[(f"{D1}_1", f"{D1}_2")] == 2
    assert requested_chi_by_bond[("system", f"{D2}_0")] == 3
    assert requested_chi_by_bond[(f"{D2}_0", f"{D2}_1")] == 3
    assert requested_chi_by_bond[(f"{D2}_1", f"{D2}_2")] == 2
    assert requested_chi_by_bond[("system", f"{C}_0")] == 3
    assert requested_chi_by_bond[(f"{C}_0", f"{C}_1")] == 3
    assert requested_chi_by_bond[(f"{C}_1", f"{C}_2")] == 2

    chi = _cap_chi(tns, requested_chi_by_bond=requested_chi_by_bond)
    assert chi[("system", f"{D1}_0")] == 3
    assert chi[(f"{D1}_0", f"{D1}_1")] == 3
    assert chi[(f"{D1}_1", f"{D1}_2")] == 2
    assert chi[("system", f"{D2}_0")] == 3
    assert chi[(f"{D2}_0", f"{D2}_1")] == 3
    assert chi[(f"{D2}_1", f"{D2}_2")] == 2
    assert chi[("system", f"{C}_0")] == 3
    assert chi[(f"{C}_0", f"{C}_1")] == 3
    assert chi[(f"{C}_1", f"{C}_2")] == 2

    embedded = embed_chi(tns, requested_chi_by_bond=requested_chi_by_bond)
    assert embedded.site_tensors["system"].shape == (1, 3, 3, 3, 3)
    assert embedded.site_tensors[f"{D1}_0"].shape == (3, 3, 3)
    assert embedded.site_tensors[f"{D1}_1"].shape == (3, 2, 3)
    assert embedded.site_tensors[f"{D1}_2"].shape == (2, 3)
    assert embedded.site_tensors[f"{D2}_0"].shape == (3, 3, 3)
    assert embedded.site_tensors[f"{D2}_1"].shape == (3, 2, 2)
    assert embedded.site_tensors[f"{C}_0"].shape == (3, 3, 3)
    assert embedded.site_tensors[f"{C}_1"].shape == (3, 2, 2)
