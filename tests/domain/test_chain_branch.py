from __future__ import annotations

import numpy as np
import pytest

from chain_mapping import ChainCoeffs
from molecular_systems import ChiProfile
from molecular_systems.bath_chains import bosonic_number
from molecular_systems.bath_chains.layout import ChainBranch
from molecular_systems.bath_chains.observables import build_fock_site_ops, parse_fock_edge_label, parse_fock_occ_label


def test_chi_prof_dims_and_constructor_coercion() -> None:
    prof = ChiProfile(chi_max=np.int64(5), chi_min=2.0, center=np.float64(0.25), sharpness=6)

    assert prof.chi_max == 5
    assert prof.chi_min == 2
    assert prof.center == 0.25
    assert prof.sharpness == 6.0
    assert prof.dims(1) == [5]

    resolved = prof.dims(4)
    assert resolved[0] == 5
    assert resolved[-1] == 2
    assert all(isinstance(dim, int) for dim in resolved)


def test_chi_prof_rejects_invalid_direct_vals() -> None:
    with pytest.raises(ValueError, match="chi_max must be >= chi_min"):
        ChiProfile(chi_max=2, chi_min=3, center=0.25, sharpness=6.0)

    with pytest.raises(ValueError, match="must be <= 1"):
        ChiProfile(chi_max=3, chi_min=2, center=1.5, sharpness=6.0)


def _coeffs(n: int) -> ChainCoeffs:
    ramp = np.arange(n, dtype=float)
    return ChainCoeffs("D1", ramp, np.full(n, 0.1), (ramp,), lrc_coords=("D2",), adj_poly_overlaps=ramp[:-1], temp_K=0.0)


def test_chain_branch_builds_branch_metadata() -> None:
    prof = ChiProfile(chi_max=4, chi_min=2, center=0.0, sharpness=6.0)
    branch = ChainBranch(_coeffs(3), parent="sys", fock_dims=(5, 4, 3), chi_dims=tuple(prof.dims(3)))

    assert branch.anchor == "D1"
    assert branch.sites == ("bath_D1_0", "bath_D1_1", "bath_D1_2")
    assert branch.bonds() == (("sys", "bath_D1_0"), ("bath_D1_0", "bath_D1_1"), ("bath_D1_1", "bath_D1_2"))
    assert branch.requested_chi_by_bond() == {("sys", "bath_D1_0"): 4, ("bath_D1_0", "bath_D1_1"): 3, ("bath_D1_1", "bath_D1_2"): 2}

    operators = build_fock_site_ops(branch, fock_edge_offset=0)
    assert [operator.label for operator in operators] == [
        "fock_occ_bath_D1_0",
        "fock_occ_sq_bath_D1_0",
        "fock_edge_0_bath_D1_0",
        "fock_occ_bath_D1_1",
        "fock_occ_sq_bath_D1_1",
        "fock_edge_0_bath_D1_1",
        "fock_occ_bath_D1_2",
        "fock_occ_sq_bath_D1_2",
        "fock_edge_0_bath_D1_2",
    ]
    assert [operator.site for operator in operators] == [site for site in branch.sites for _ in range(3)]
    assert np.allclose(operators[0].matrix, bosonic_number(5))
    assert np.allclose(operators[6].matrix, bosonic_number(3))
    assert [parse_fock_occ_label(operator.label) for operator in operators[:3]] == ["bath_D1_0", None, None]
    assert [parse_fock_edge_label(operator.label) for operator in operators[:3]] == [None, None, (0, "bath_D1_0")]


def test_chain_branch_truncates_coeffs_to_its_length() -> None:
    coeffs = _coeffs(5)
    branch = ChainBranch(coeffs, parent="sys", fock_dims=(2, 2), chi_dims=(2, 2))

    np.testing.assert_array_equal(branch.coeffs.ose_prof, [0.0, 1.0])
    np.testing.assert_array_equal(branch.coeffs.nnc_prof, [0.1, 0.1])
    np.testing.assert_array_equal(branch.coeffs.lrc_profs[0], [0.0, 1.0])
    np.testing.assert_array_equal(branch.coeffs.adj_poly_overlaps, [0.0])
    assert branch.coeffs.lrc_coords == ("D2",)
    assert len(coeffs.ose_prof) == 5


def test_chain_branch_rejects_invalid_lengths() -> None:
    with pytest.raises(ValueError, match="fock_dims must be non-empty"):
        ChainBranch(_coeffs(2), parent="sys", fock_dims=(), chi_dims=())

    with pytest.raises(ValueError, match="same length"):
        ChainBranch(_coeffs(2), parent="sys", fock_dims=(2,), chi_dims=(2, 2))

    with pytest.raises(ValueError, match="Chain D1 has only 2 coefficients, requested 3"):
        ChainBranch(_coeffs(2), parent="sys", fock_dims=(2, 2, 2), chi_dims=(2, 2, 2))
