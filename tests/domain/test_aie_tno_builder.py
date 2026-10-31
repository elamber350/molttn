from __future__ import annotations

import numpy as np
import pytest
from _system_helpers import D1, D2, C, methylene_blue_coeffs, methylene_blue_config

from chain_mapping import Bath, ChainCoeffs
from _molecules import METHYLENE_BLUE, METHYLENE_BLUE_BLOCKS
from molecular_systems.lvc.network import SYS_SITE, build_tno, elec_source_operators, resolve_network
from tests._dense_tree_helpers import dense_matrix_from_tno


def test_tno_topology_and_root_entries() -> None:
    system, ttn_config = methylene_blue_config(chain_len=2, fock_dim_prof_by_coord={"*": (3,)})
    bath = methylene_blue_coeffs(chain_len=2)
    tno = build_tno(resolve_network(system, bath, ttn_config=ttn_config))

    assert tno.topology.children_of(SYS_SITE) == (f"{D1}_0", f"{D2}_0", f"{C}_0")
    # Slots per child: identity, anchor, long-range sources, Hamiltonian.
    assert tno.site_tensors[SYS_SITE].shape == (1, 4, 4, 3, 3, 3)
    assert tno.site_tensors[f"{D1}_0"].shape == (4, 5, 3, 3)
    assert tno.site_tensors[f"{D2}_0"].shape == (4, 5, 3, 3)
    assert tno.site_tensors[f"{C}_0"].shape == (3, 4, 3, 3)

    root = tno.site_tensors[SYS_SITE]
    operators = elec_source_operators(METHYLENE_BLUE)
    kappa = {record.anchor: record.nnc_prof[0] for record in bath.chains}
    assert np.allclose(root[0, 1, 0, 0], kappa["D1"] * operators["D1"])
    assert np.allclose(root[0, 2, 0, 0], operators["D2"])
    assert np.allclose(root[0, 0, 1, 0], kappa["D2"] * operators["D2"])
    assert np.allclose(root[0, 0, 0, 1], kappa["D1_D2"] * operators["D1_D2"])
    assert np.allclose(root[0, 0, 0, 2], np.eye(3))


@pytest.mark.parametrize("n", [1, 3])
def test_zero_lrc_removal_preserves_ham(n: int) -> None:
    system, ttn_config = methylene_blue_config(chain_len=n, fock_dim_prof_by_coord={"*": (2,), "D1_D2": (1,)})

    def bath(with_zero_channel: bool) -> Bath:
        lrc_profs = (np.zeros(n),) if with_zero_channel else ()
        chains = (
            ChainCoeffs("D1", np.linspace(0.1, 0.3, n), np.full(n, 0.02), (np.full(n, 0.01),), lrc_coords=("D2",), temp_K=0.0),
            ChainCoeffs("D2", np.linspace(0.2, 0.4, n), np.full(n, 0.03), lrc_profs, lrc_coords=("D1",) if with_zero_channel else (), temp_K=0.0),
            ChainCoeffs("D1_D2", np.full(n, 0.5), np.full(n, 0.04), temp_K=0.0),
        )
        return Bath(chains, correlation_blocks=METHYLENE_BLUE_BLOCKS)

    tno = build_tno(resolve_network(system, bath(False), ttn_config=ttn_config))
    padded = build_tno(resolve_network(system, bath(True), ttn_config=ttn_config))
    assert tno.site_tensors[SYS_SITE].shape == (1, 4, 3, 3, 3, 3)
    for prefix, channels in ((D1, 1), (D2, 0)):
        for idx in range(n):
            left = 3 + channels if idx == 0 else 4 + channels
            shape = (left, 2, 2) if idx == n - 1 else (left, 4 + channels, 2, 2)
            assert tno.site_tensors[f"{prefix}_{idx}"].shape == shape
    np.testing.assert_allclose(dense_matrix_from_tno(tno), dense_matrix_from_tno(padded), atol=1e-14, rtol=0)
