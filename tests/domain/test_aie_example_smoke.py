from __future__ import annotations

from _system_helpers import D1, D2, C, methylene_blue_coeffs, methylene_blue_config

from molecular_systems import ChiProfile
from molecular_systems.lvc.network import build_initial_tns, build_requested_chi, build_site_ops, build_tno, resolve_network
from treetn import embed_chi, evolve
from treetn.networks import validate_tns_tno_compatibility


def _evolve(system, bath, *, ttn_config):
    tno = build_tno(resolve_network(system, bath, ttn_config=ttn_config))
    tns = embed_chi(
        build_initial_tns(resolve_network(system, bath, ttn_config=ttn_config)), requested_chi_by_bond=build_requested_chi(resolve_network(system, bath, ttn_config=ttn_config))
    )
    validate_tns_tno_compatibility(tns, tno)
    return evolve(tns, tno, evolve_times=[0.0, 1.0], site_ops=build_site_ops(resolve_network(system, bath, ttn_config=ttn_config), fock_edge_offset=0))


def test_aie_build_and_evolve_smoke() -> None:
    system, ttn_config = methylene_blue_config()
    result = _evolve(system, methylene_blue_coeffs(), ttn_config=ttn_config)
    assert not hasattr(result, "hist")
    assert "system" in result.latest_tns.site_tensors


def test_aie_evolve_smoke_auto_requested_chi_oversized_equal_branch_requested_chi() -> None:
    system, ttn_config = methylene_blue_config(
        chi_prof_by_coord={"*": ChiProfile(chi_max=99, chi_min=99, center=0.0, sharpness=6.0)},
        chain_max_len_by_coord={"D1": 2, "D2": 1, "D1_D2": 1},
    )
    result = _evolve(system, methylene_blue_coeffs(chain_len=2), ttn_config=ttn_config)

    assert result.latest_tns.site_tensors["system"].shape == (1, 4, 2, 2, 3)
    assert result.latest_tns.site_tensors[f"{D1}_0"].shape == (4, 2, 2)
    assert result.latest_tns.site_tensors[f"{D1}_1"].shape == (2, 2)
    assert result.latest_tns.site_tensors[f"{D2}_0"].shape == (2, 2)
    assert result.latest_tns.site_tensors[f"{C}_0"].shape == (2, 2)
