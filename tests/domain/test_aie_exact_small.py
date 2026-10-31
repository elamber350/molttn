from __future__ import annotations

import numpy as np
from _system_helpers import system_config

from chain_mapping import Bath, ChainCoeffs
from molecular_systems import ChiProfile, ElectronicSystem, TTNConfig
from _molecules import METHYLENE_BLUE, METHYLENE_BLUE_BLOCKS
from molecular_systems.lvc.network import build_initial_tns, build_requested_chi, build_site_ops, build_tno, resolve_network
from tests._dense_tree_helpers import dense_matrix_from_tno, dense_state_from_tns, exact_evolution
from treetn import evolve
from treetn.networks import embed_chi


def _build_config() -> tuple[ElectronicSystem, TTNConfig]:
    shift = 0.415 / 27.211386245988
    return system_config(
        system=METHYLENE_BLUE,
        energies=(0.16362248909798904 - shift, 0.17237880283375867 - shift),
        couplings=(0.00019190622820434788,),
        dipoles=(0.49521456073613873, 2.1986185563837273),
        fock_dim_prof_by_coord={"*": (2,)},
        chi_prof_by_coord={"*": ChiProfile(chi_max=3, chi_min=3, center=0.0, sharpness=6.0)},
    )


def _build_coeffs() -> Bath:
    chains = (
        ChainCoeffs("D1", np.array([0.081, 0.094]), np.array([0.0123, 0.021]), (np.array([0.008, -0.011]),), lrc_coords=("D2",), temp_K=0.0, gauge="symmetric"),
        ChainCoeffs("D2", np.array([0.076, 0.089]), np.array([-0.0175, 0.019]), (np.array([-0.007, 0.010]),), lrc_coords=("D1",), temp_K=0.0, gauge="symmetric"),
        ChainCoeffs("D1_D2", np.array([0.064, 0.078]), np.array([0.0061, 0.015]), temp_K=0.0, gauge="symmetric"),
    )
    return Bath(chains, correlation_blocks=METHYLENE_BLUE_BLOCKS)


def test_aie_evolve_matches_dense_exact_for_short_time() -> None:
    system, ttn_config = _build_config()
    evolve_times = np.linspace(0.0, 1.0, 5)
    bath = _build_coeffs()
    tno = build_tno(resolve_network(system, bath, ttn_config=ttn_config))
    tns = build_initial_tns(resolve_network(system, bath, ttn_config=ttn_config))
    operators = build_site_ops(resolve_network(system, bath, ttn_config=ttn_config), fock_edge_offset=0)
    requested_chi_by_bond = build_requested_chi(resolve_network(system, bath, ttn_config=ttn_config))

    dense_h = dense_matrix_from_tno(tno)
    tns = embed_chi(tns, requested_chi_by_bond=requested_chi_by_bond)
    psi0 = dense_state_from_tns(tns)
    exact_states = exact_evolution(dense_h, psi0, evolve_times)

    result = evolve(tns, tno, evolve_times=evolve_times, site_ops=operators)

    obs_dense = {}
    for spec in operators:
        local_ops = []
        for site in tno.topology.parents_first_sites():
            local_ops.append(
                spec.matrix if site == spec.site else np.eye(tno.phys_dim_by_site[site], dtype=np.complex128)
            )
        op = local_ops[0]
        for local in local_ops[1:]:
            op = np.kron(op, local)
        obs_dense[spec.label] = op

    max_error = 0.0
    for label, op in obs_dense.items():
        exact_vals = np.asarray([np.vdot(state, op @ state) for state in exact_states], dtype=np.complex128)
        error = float(np.max(np.abs(result.measurements_by_label[label] - exact_vals)))
        max_error = max(max_error, error)
    assert max_error < 1e-2
