from __future__ import annotations

import numpy as np
from _system_helpers import D1, D2, C, methylene_blue_coeffs, methylene_blue_config

from molecular_systems.bath_chains import bosonic_number
from molecular_systems.lvc.network import SYS_SITE, build_site_ops, resolve_network


def test_site_op_labels_and_sites() -> None:
    system, ttn_config = methylene_blue_config(
        chain_max_len_by_coord={"D1": 2, "D2": 1, "D1_D2": 2},
        fock_dim_prof_by_coord={"D1": (3,), "D2": (4,), "D1_D2": (5,)},
        dipoles=(0.4, 0.7),
    )

    operators = build_site_ops(resolve_network(system, methylene_blue_coeffs(chain_len=2), ttn_config=ttn_config), fock_edge_offset=0)

    assert [operator.label for operator in operators] == [
        "dcf", "dcf_D1", "dcf_D2", "S0", "D1", "D2", "S0D1", "S0D2", "D1D2",
        "fock_occ_bath_D1_0", "fock_occ_sq_bath_D1_0", f"fock_edge_0_{D1}_0",
        "fock_occ_bath_D1_1", "fock_occ_sq_bath_D1_1", f"fock_edge_0_{D1}_1",
        "fock_occ_bath_D2_0", "fock_occ_sq_bath_D2_0", f"fock_edge_0_{D2}_0",
        "fock_occ_bath_D1_D2_0", "fock_occ_sq_bath_D1_D2_0", f"fock_edge_0_{C}_0",
        "fock_occ_bath_D1_D2_1", "fock_occ_sq_bath_D1_D2_1", f"fock_edge_0_{C}_1",
        f"s0_leak_{D1}_0", f"s0_leak_{D1}_1", f"s0_leak_{D2}_0", f"s0_leak_{C}_0", f"s0_leak_{C}_1",
    ]
    system, ttn_config = methylene_blue_config(chain_max_len_by_coord={"D1": 5, "D2": 1, "D1_D2": 1}, fock_dim_prof_by_coord={"D1": (3,), "D2": (4,), "D1_D2": (5,)})
    net = resolve_network(system, methylene_blue_coeffs(chain_len=5), ttn_config=ttn_config)
    assert [operator.label for operator in build_site_ops(net, fock_edge_offset=0) if operator.label.startswith("s0_leak_")] == [
        f"s0_leak_{D1}_0", f"s0_leak_{D1}_1", f"s0_leak_{D1}_2", f"s0_leak_{D2}_0", f"s0_leak_{C}_0",
    ]
    sites = {operator.label: operator.site for operator in operators}
    assert sites["fock_occ_bath_D1_1"] == f"{D1}_1"
    assert sites["fock_occ_bath_D1_D2_0"] == f"{C}_0"
    assert sites["dcf"] == sites["S0"] == SYS_SITE


def test_site_ops_use_tree_basis_physics_and_per_site_fock_dims() -> None:
    system, ttn_config = methylene_blue_config(
        chain_max_len_by_coord={"D1": 3, "D2": 2, "D1_D2": 2},
        fock_dim_prof_by_coord={"D1": (3, 2), "D2": (4, 2), "D1_D2": (5, 3)},
        dipoles=(0.4, 0.7),
    )
    net = resolve_network(system, methylene_blue_coeffs(chain_len=3), ttn_config=ttn_config)
    operators = {operator.label: operator for operator in build_site_ops(net, fock_edge_offset=0)}

    basis = np.eye(3)
    labels = ("S0", "D1", "D2")
    for i in range(3):
        assert np.allclose(operators[labels[i]].matrix, np.outer(basis[i], basis[i]))
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert np.allclose(operators[f"{labels[i]}{labels[j]}"].matrix, np.outer(basis[i], basis[j]))
    assert np.allclose(operators["dcf_D1"].matrix, 0.4 * np.outer(basis[0], basis[1]))
    assert np.allclose(operators["dcf_D2"].matrix, 0.7 * np.outer(basis[0], basis[2]))
    assert np.allclose(operators["dcf"].matrix, operators["dcf_D1"].matrix + operators["dcf_D2"].matrix)

    n1 = bosonic_number(3)
    assert np.allclose(operators["fock_occ_bath_D1_0"].matrix, n1)
    assert np.allclose(operators["fock_occ_sq_bath_D1_0"].matrix, n1 @ n1)
    for label, dim in (("bath_D1_1", 2), ("bath_D1_2", 2), ("bath_D2_0", 4), ("bath_D2_1", 2), ("bath_D1_D2_0", 5), ("bath_D1_D2_1", 3)):
        assert np.allclose(operators[f"fock_occ_{label}"].matrix, bosonic_number(dim))
