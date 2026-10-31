from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
import pytest
from _system_helpers import CHAIN_GROWTH, D1, D2, FOCK_GROWTH, C, methylene_blue_coeffs, methylene_blue_config, system_config

from molecular_systems import ChainGrowth, ChiProfile, ElectronicSystem, FockGrowth, TTNConfig
from molecular_systems.bath_chains.adaptive import initial_chain_fock_dims
from _molecules import METHYLENE_BLUE
from molecular_systems.lvc.network import build_elec_ham, build_initial_tns, build_tno, resolve_network

PROFS = {"D1": (3, 2), "D2": (4, 2), "D1_D2": (5, 3)}


def test_config_resolves_compact_fock_profs() -> None:
    system, ttn_config = methylene_blue_config(chain_len=3, fock_dim_prof_by_coord=PROFS)
    bath = methylene_blue_coeffs(chain_len=3)

    assert {branch.anchor: branch.fock_dims for branch in resolve_network(system, bath, ttn_config=ttn_config).branches} == {"D1": (3, 2, 2), "D2": (4, 2, 2), "D1_D2": (5, 3, 3)}
    assert ttn_config.fock_dims("D1", 3) == (3, 2, 2)
    assert methylene_blue_config(fock_dim_prof_by_coord={"*": (4,)})[1].fock_dims("D2", 2) == (4, 4)


@pytest.mark.parametrize("overrides", [{}, {"D1": (6,)}, {"D1": (6,), "D2": (4, 3)}])
def test_wildcard_prof_and_partial_overrides(overrides) -> None:
    system, ttn_config = methylene_blue_config(chain_len=3, fock_dim_prof_by_coord={"*": (5, 4)} | overrides)
    branches = {branch.anchor: branch.fock_dims for branch in resolve_network(system, methylene_blue_coeffs(chain_len=3), ttn_config=ttn_config).branches}
    assert branches["D1"] == ((6, 6, 6) if "D1" in overrides else (5, 4, 4))
    assert branches["D2"] == ((4, 3, 3) if "D2" in overrides else (5, 4, 4))
    assert branches["D1_D2"] == (5, 4, 4)


def test_config_normalizes_and_copies_profs() -> None:
    shared = [5, 4]
    special = [6, 3]
    overrides = {"*": shared, "D1": special}
    system, ttn_config = methylene_blue_config(fock_dim_prof_by_coord=overrides)
    shared.clear()
    special.clear()
    overrides.clear()
    assert ttn_config.fock_dim_prof_by_coord == {"*": (5, 4), "D1": (6, 3)}


def test_config_resolves_default_and_per_chain_chi_prof_by_chain() -> None:
    default = ChiProfile(chi_max=4, chi_min=2, center=0.2, sharpness=5.0)
    special = ChiProfile(chi_max=5, chi_min=3, center=0.1, sharpness=7.0)
    system, ttn_config = methylene_blue_config(chi_prof_by_coord={"*": default, "D1_D2": special})
    branches = resolve_network(system, methylene_blue_coeffs(), ttn_config=ttn_config).branches
    expected = {"D1": default, "D2": default, "D1_D2": special}
    assert {branch.anchor: branch.chi_dims for branch in branches} == {branch.anchor: tuple(expected[branch.anchor].dims(len(branch.sites))) for branch in branches}


def test_builders_support_heterogeneous_site_dims() -> None:
    system, ttn_config = methylene_blue_config(chain_len=3, fock_dim_prof_by_coord=PROFS)
    bath = methylene_blue_coeffs(chain_len=3)

    tno = build_tno(resolve_network(system, bath, ttn_config=ttn_config))
    tns = build_initial_tns(resolve_network(system, bath, ttn_config=ttn_config))

    assert tno.site_tensors[f"{D1}_0"].shape == (4, 5, 3, 3)
    assert tno.site_tensors[f"{D1}_1"].shape == (5, 5, 2, 2)
    assert tno.site_tensors[f"{D1}_2"].shape == (5, 2, 2)
    assert tno.site_tensors[f"{D2}_0"].shape == (4, 5, 4, 4)
    assert tno.site_tensors[f"{D2}_1"].shape == (5, 5, 2, 2)
    assert tno.site_tensors[f"{C}_0"].shape == (3, 4, 5, 5)
    assert tno.site_tensors[f"{C}_1"].shape == (4, 4, 3, 3)
    assert tno.site_tensors[f"{C}_2"].shape == (4, 3, 3)

    assert tns.site_tensors[f"{D1}_0"].shape == (1, 1, 3)
    assert tns.site_tensors[f"{D1}_2"].shape == (1, 2)
    assert tns.site_tensors[f"{C}_0"].shape == (1, 1, 5)
    assert tns.site_tensors[f"{C}_2"].shape == (1, 3)


def test_builders_use_shared_initial_dims_for_vacuum_and_hamiltonian() -> None:
    system, ttn_config = methylene_blue_config(chain_len=3, fock_dim_prof_by_coord=PROFS)
    bath = methylene_blue_coeffs(chain_len=3)
    branches = resolve_network(system, bath, ttn_config=ttn_config).branches
    dims = initial_chain_fock_dims(branches, {branch.anchor: 1 for branch in branches})
    tns = build_initial_tns(resolve_network(system, bath, ttn_config=ttn_config), phys_dim_by_site=dims)
    tno = build_tno(resolve_network(system, bath, ttn_config=ttn_config), phys_dim_by_site=tns.phys_dim_by_site)

    for branch in branches:
        for i, site in enumerate(branch.sites):
            expected_dim = branch.fock_dims[i] if i == 0 else 1
            assert tns.site_tensors[site].shape[-1] == expected_dim
            assert tno.site_tensors[site].shape[-2:] == (expected_dim, expected_dim)
            np.testing.assert_array_equal(tns.site_tensors[site].reshape(-1), np.eye(1, expected_dim)[0])


def test_config_rejects_missing_and_invalid_fields() -> None:
    with pytest.raises(TypeError, match="missing .* required keyword-only arguments"):
        ElectronicSystem()
    with pytest.raises(TypeError, match="missing .* required keyword-only arguments"):
        TTNConfig()
    with pytest.raises(ValueError, match="energies must contain 2 entries"):
        system_config(system=METHYLENE_BLUE, energies=(0.1,))
    with pytest.raises(ValueError, match="Bond profs must be ChiProfile"):
        methylene_blue_config(chi_prof_by_coord={"*": None})
    for prof in (2, ()):
        with pytest.raises(ValueError, match="must be a non-empty list/tuple"):
            methylene_blue_config(fock_dim_prof_by_coord=PROFS | {"D1": prof})
    with pytest.raises(ValueError, match="has length 3 > chain_len=2"):
        system, ttn_config = methylene_blue_config(chain_len=2, fock_dim_prof_by_coord=PROFS | {"D1": (3, 2, 2)})
        resolve_network(system, methylene_blue_coeffs(chain_len=2), ttn_config=ttn_config).branches
    with pytest.raises(ValueError, match="router_layout must be a RouterLayout"):
        methylene_blue_config(router_layout="binary")


@pytest.mark.parametrize("cls", [ChainGrowth, FockGrowth])
def test_growth_thresh_rejects_invalid_vals(cls):
    source = CHAIN_GROWTH if cls is ChainGrowth else FOCK_GROWTH
    for value in (None, 0, 1, float("nan")):
        with pytest.raises(TypeError if value is None else ValueError, match=f"{cls.__name__}.thresh"):
            replace(source, thresh=value)


def test_lrc_prof_cap_frac_is_required_but_explicit_none_disables_weight_sizing():
    assert replace(CHAIN_GROWTH, lrc_prof_cap_frac=None).lrc_prof_cap_frac is None
    for value in (-0.1, 1.1, True, "0.99", float("nan"), float("inf")):
        with pytest.raises(TypeError if isinstance(value, (bool, str)) else ValueError):
            replace(CHAIN_GROWTH, lrc_prof_cap_frac=value)


@pytest.mark.parametrize(
    ("cls", "missing"),
    [(cls, field.name) for cls in (ElectronicSystem, TTNConfig, ChainGrowth, FockGrowth) for field in fields(cls) if not (cls is ElectronicSystem and field.name == "energy_ref")],
)
def test_configuration_fields_except_energy_ref_are_required(cls, missing):
    system, ttn_config = methylene_blue_config()
    source = {ElectronicSystem: system, TTNConfig: ttn_config, ChainGrowth: CHAIN_GROWTH, FockGrowth: FOCK_GROWTH}[cls]
    kwargs = {field.name: getattr(source, field.name) for field in fields(cls)}
    del kwargs[missing]
    with pytest.raises(TypeError, match=missing):
        cls(**kwargs)


@pytest.mark.parametrize("field", ["couplings", "dipoles"])
def test_electronic_parameters_reject_none(field):
    with pytest.raises(ValueError, match=field):
        methylene_blue_config(**{field: None})


def test_omitted_energy_ref_uses_the_mean_excitation_energy():
    system = replace(METHYLENE_BLUE, energies=(1.0, 3.0), couplings=(0.0,), dipoles=(1.0, 1.0))
    assert system.energy_ref is None
    assert system.frame_energy == 2.0


def test_electronic_system_preserves_flat_saved_run_metadata():
    system = replace(METHYLENE_BLUE, energies=(1.0, 3.0), couplings=(0.0,), dipoles=(1.0, 1.0))
    assert system.run_metadata() == {"model": "methylene_blue", "energies": (1.0, 3.0), "couplings": (0.0,), "dipoles": (1.0, 1.0), "energy_ref": None}


def test_fock_prof_overrides_reject_unknown_coords():
    with pytest.raises(ValueError, match="Unknown coordinates in fock_dim_prof_by_coord.*unknown"):
        system, ttn_config = methylene_blue_config(fock_dim_prof_by_coord={"unknown": (2,)})
        build_tno(resolve_network(system, methylene_blue_coeffs(), ttn_config=ttn_config))


@pytest.mark.parametrize("prof", [None, 2, (), [], (0,), (-1,), (True,), (2.5,)])
@pytest.mark.parametrize("key", ["*", "D1"])
def test_fock_profs_reject_invalid_wildcard_and_override_vals(key, prof):
    with pytest.raises(TypeError if prof == (True,) else ValueError, match="fock_dim_prof_by_coord"):
        methylene_blue_config(fock_dim_prof_by_coord={"*": (2,), key: prof})


@pytest.mark.parametrize("field", ["fock_dim_prof_by_coord", "chi_prof_by_coord"])
def test_profs_must_cover_every_coord(field):
    value = {"D1": (2,)} if field == "fock_dim_prof_by_coord" else {"D1": ChiProfile(2, 2, 0.0, 6.0)}
    system, ttn_config = methylene_blue_config(**{field: value})
    with pytest.raises(ValueError, match=f"{field} must set '\\*' or cover these coordinates: \\['D2', 'D1_D2'\\]"):
        resolve_network(system, methylene_blue_coeffs(), ttn_config=ttn_config)


def test_chain_max_len_wildcard_and_overrides():
    system, ttn_config = methylene_blue_config(chain_max_len_by_coord={"*": 3, "D1_D2": 2}, fock_dim_prof_by_coord={"*": (1,)})
    branches = resolve_network(system, methylene_blue_coeffs(chain_len=4), ttn_config=ttn_config).branches
    assert {branch.anchor: len(branch.sites) for branch in branches} == {"D1": 3, "D2": 3, "D1_D2": 2}
    assert ttn_config.chain_max_len("D1", 4) == 3
    assert replace(ttn_config, chain_max_len_by_coord={"D1": 2}).chain_max_len("D2", 4) == 4


def test_wildcard_prof_cannot_exceed_chain_length():
    system, ttn_config = methylene_blue_config(chain_len=2, fock_dim_prof_by_coord={"*": (5, 4, 3)})
    with pytest.raises(ValueError, match="fock_dim_prof_by_coord\\['\\*'\\] has length 3 > chain_len=2"):
        resolve_network(system, methylene_blue_coeffs(chain_len=2), ttn_config=ttn_config).branches


def test_elec_ham_needs_no_ttn_configuration():
    system = replace(METHYLENE_BLUE, energies=(1.0, 3.0), couplings=(0.25,), dipoles=(1.0, 1.0), energy_ref=None)
    np.testing.assert_array_equal(build_elec_ham(system), [[0, 0, 0], [0, -1, 0.25], [0, 0.25, 1]])
    assert system.dipoles == (1.0, 1.0)


@pytest.mark.parametrize("fraction", [0, 0.9, 0.999, 1])
def test_lrc_prof_cap_frac_accepts_unit_interval(fraction):
    assert replace(CHAIN_GROWTH, lrc_prof_cap_frac=fraction).lrc_prof_cap_frac == fraction
