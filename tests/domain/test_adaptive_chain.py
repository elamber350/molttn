from dataclasses import replace

import h5py
import numpy as np
import pytest
from _system_helpers import CHAIN_GROWTH, D1, FOCK_GROWTH, methylene_blue_coeffs, methylene_blue_config, write_methylene_blue_coeffs

from chain_mapping import ChainCoeffs
from molecular_systems import ChiProfile, run_lvc_aie
from molecular_systems.bath_chains.adaptive import initial_chain_fock_dims, initial_chain_lengths, make_chain_grow_hook
from molecular_systems.bath_chains.layout import ChainBranch
from molecular_systems.lvc import network
from treetn.networks import validate_tns_tno_compatibility

pytestmark = pytest.mark.integration


def _branch(anchor, fock_dims, lrc_profs=()):
    """Branch with zero on-site and nearest-neighbour coefficients; 'lrc_profs' may extend past the branch."""
    n = max([len(fock_dims), *(len(lrc_prof) for lrc_prof in lrc_profs)])
    coeffs = ChainCoeffs(anchor, np.zeros(n), np.zeros(n), tuple(lrc_profs), lrc_coords=tuple(f"c{i}" for i in range(len(lrc_profs))), temp_K=0.0)
    return ChainBranch(coeffs, "sys", fock_dims=fock_dims, chi_dims=(2,) * len(fock_dims))


def test_initial_lengths_capture_requested_weight():
    # Squared weights 1, 1e-2, 1e-4, 1e-6: the first two sites capture at least 99.9%. The 5.0 lies past the branch.
    lrc_prof = np.array([1.0, 0.1, 0.01, 0.001, 0, 0, 0, 0, 5.0])
    branches = (_branch("local", (2,) * 8), _branch("lrc", (2,) * 8, [lrc_prof]), _branch("zero", (2,) * 8, [np.zeros(8)]), _branch("short", (2,) * 3))
    assert initial_chain_lengths(branches, chain_init_len=1, lrc_prof_cap_frac=0.999) == {"local": 1, "lrc": 2, "zero": 1, "short": 1}
    assert initial_chain_lengths(branches, chain_init_len=5, lrc_prof_cap_frac=0.9999999) == {"local": 5, "lrc": 5, "zero": 5, "short": 3}
    assert initial_chain_lengths(branches, chain_init_len=1, lrc_prof_cap_frac=None)["lrc"] == 1


@pytest.mark.parametrize("fraction, expected", [(0, 1), (0.25, 2), (0.5, 2), (0.75, 4), (1, 4)])
def test_initial_lengths_capture_each_channel_including_endpoints(fraction, expected):
    branches = (_branch("lrc", (2,) * 6, [np.array([1, 1, 1, 1, 0, 0]), np.array([0, 1, 0, 1, 0, 0])]), _branch("zero", (2,) * 6, [np.zeros(6)]))
    lengths = initial_chain_lengths(branches, chain_init_len=1, lrc_prof_cap_frac=fraction)
    assert lengths == {"lrc": expected, "zero": 1}


def test_initial_dims_preserve_configured_activation_dims():
    branch = _branch("Qx", (5, 3, 2))
    assert initial_chain_fock_dims((branch,), {"Qx": 1}) == {"bath_Qx_0": 5, "bath_Qx_1": 1, "bath_Qx_2": 1}
    assert initial_chain_fock_dims((branch,), {"Qx": 3}) == {"bath_Qx_0": 5, "bath_Qx_1": 3, "bath_Qx_2": 2}
    assert branch.fock_dims == (5, 3, 2)


def test_initial_dims_reject_unactivatable_tail():
    branch = _branch("Qx", (2, 1))
    with pytest.raises(ValueError, match="Inactive sites on branch Qx need Fock dimensions of at least two"):
        initial_chain_fock_dims((branch,), {"Qx": 1})


def _config(chain_len):
    return methylene_blue_config(chain_len=chain_len, chi_prof_by_coord={"*": ChiProfile(chi_max=4, chi_min=4, center=0.0, sharpness=6.0)})


def _growth(**changes):
    return replace(CHAIN_GROWTH, lrc_prof_cap_frac=None, **changes)


@pytest.mark.parametrize("offset", [-1, True, 1.5, None])
def test_chain_grow_offset_rejects_invalid_vals(offset):
    with pytest.raises(TypeError if offset is None or isinstance(offset, bool) else ValueError, match="ChainGrowth.offset"):
        _growth(offset=offset)


@pytest.mark.parametrize("offset", [0, 2, 10])
def test_chain_grow_offset_accepts_nonnegative_integers(offset):
    assert _growth(offset=offset).offset == offset


@pytest.mark.parametrize("grow_step", [0, -1, 1.5, True, None, "2", np.nan, np.inf])
def test_chain_grow_step_rejects_invalid_vals(grow_step):
    with pytest.raises(TypeError if grow_step is None or isinstance(grow_step, (bool, str)) else ValueError, match="ChainGrowth.step"):
        _growth(step=grow_step)


@pytest.mark.parametrize("offset, expected_active", [(0, 3), (2, 4), (5, 4)])
def test_chain_grow_offset_selects_the_monitored_site(offset, expected_active):
    (system, ttn_config), bath = _config(6), methylene_blue_coeffs(chain_len=6)
    branches = network.resolve_network(system, bath, ttn_config=ttn_config).branches
    factories = network.bath_mpo_factories(network.resolve_network(system, bath, ttn_config=ttn_config))
    dims = initial_chain_fock_dims(branches, {branch.anchor: 3 for branch in branches})
    tns = network.build_initial_tns(network.resolve_network(system, bath, ttn_config=ttn_config), phys_dim_by_site=dims)
    tno = network.build_tno(network.resolve_network(system, bath, ttn_config=ttn_config), phys_dim_by_site=tns.phys_dim_by_site)
    measurements = {f"fock_occ_{branch.sites[i]}": float(i == 0) for branch in branches for i in range(6)}
    grow = make_chain_grow_hook(
        branches, factories, _growth(thresh=1e-4, step=1, offset=offset),
        requested_chi_by_bond=network.build_requested_chi(network.resolve_network(system, bath, ttn_config=ttn_config))
    )
    assert grow(tns, tno, measurements) is (expected_active > 3)
    for branch in branches:
        assert sum(tns.phys_dim_by_site[site] > 1 for site in branch.sites) == expected_active


@pytest.mark.parametrize("grow_step", [1, 3, 10])
def test_chain_growth_batches_are_per_branch_strict_capped_and_state_preserving(grow_step):
    (system, ttn_config), bath = _config(6), methylene_blue_coeffs(chain_len=6)
    branches = network.resolve_network(system, bath, ttn_config=ttn_config).branches
    factories = network.bath_mpo_factories(network.resolve_network(system, bath, ttn_config=ttn_config))
    dims = initial_chain_fock_dims(branches, {branch.anchor: 2 for branch in branches})
    tns = network.build_initial_tns(network.resolve_network(system, bath, ttn_config=ttn_config), phys_dim_by_site=dims)
    tno = network.build_tno(network.resolve_network(system, bath, ttn_config=ttn_config), phys_dim_by_site=tns.phys_dim_by_site)
    original = tns.copy()
    measurements = {f"fock_occ_{branch.sites[i]}": (0.2 if j == 0 else 0.1) for j, branch in enumerate(branches) for i in range(6)}
    grow = make_chain_grow_hook(
        branches, factories, _growth(thresh=0.1, step=grow_step, offset=0),
        requested_chi_by_bond=network.build_requested_chi(network.resolve_network(system, bath, ttn_config=ttn_config))
    )
    assert grow(tns, tno, measurements)
    for j, branch in enumerate(branches):
        active = min(2 + grow_step, 6) if j == 0 else 2
        assert [tns.phys_dim_by_site[site] for site in branch.sites] == [2] * active + [1] * (6 - active)
        for site in branch.sites:
            np.testing.assert_array_equal(tno.site_tensors[site], factories[site](tns.phys_dim_by_site[site]))
    for site, old in original.site_tensors.items():
        new = tns.site_tensors[site]
        np.testing.assert_array_equal(new, np.pad(old, [(0, n - o) for o, n in zip(old.shape, new.shape)]))
    assert any(dim > original.chi_by_bond[bond] for bond, dim in tns.chi_by_bond.items())
    validate_tns_tno_compatibility(tns, tno)
    for _ in range(4):
        grow(tns, tno, measurements)
    assert all(tns.phys_dim_by_site[site] == 2 for site in branches[0].sites)
    assert not grow(tns, tno, measurements)


def test_inactive_sites_are_exactly_decoupled(tmp_path):
    path = tmp_path / "coeffs.h5"
    write_methylene_blue_coeffs(path, chain_len=6)
    options = dict(bath_path=path, temp_K=0, backend="numpy", evolve_times_by_mode={"absorption": np.linspace(0, 0.5, 6)}, fock_growth=None)
    system, ttn_config = _config(6)
    grown = run_lvc_aie(system, ttn_config=ttn_config, chain_growth=_growth(init_len=2, thresh=0.999), **options)["absorption"].evolution
    system, ttn_config = _config(2)
    short = run_lvc_aie(system, ttn_config=ttn_config, chain_growth=None, **options)["absorption"].evolution
    assert grown.latest_tns.phys_dim_by_site[f"{D1}_2"] == 1
    for label, vals in short.measurements_by_label.items():
        np.testing.assert_allclose(grown.measurements_by_label[label], vals, atol=1e-12)


@pytest.mark.parametrize("grow_step", [1, 3])
def test_grow_matches_across_checkpoint_resume(tmp_path, grow_step):
    path = tmp_path / "coeffs.h5"
    write_methylene_blue_coeffs(path, chain_len=6)
    system, ttn_config = _config(6)
    chain_growth = _growth(init_len=2, thresh=1e-12, offset=1, step=grow_step)
    times = np.linspace(0, 0.3, 7)
    options = dict(
        bath_path=path, temp_K=0, backend="numpy", schmidt_times_by_mode={"absorption": times[1:]}, chain_growth=chain_growth,
        fock_growth=replace(FOCK_GROWTH, thresh=1e-10),
    )
    full = run_lvc_aie(
        system, ttn_config=ttn_config,
        **options,
        evolve_times_by_mode={"absorption": times},
        ckpt_times_by_mode={"absorption": [times[2]]},
        write_times_by_mode={"absorption": times[1:]},
        output_dir=tmp_path / "out",
    )["absorption"].evolution
    with h5py.File(tmp_path / "out" / "absorption" / f"absorption_t{np.format_float_positional(times[2], trim='-')}.h5", "r") as h5_file:
        assert h5_file["metadata"]["chain_growth"]["step"][()] == grow_step
    continued = run_lvc_aie(
        system,
        ttn_config=ttn_config,
        **options,
        evolve_times_by_mode={"absorption": times},
        resume_from=(tmp_path / "out" / "absorption" / f"absorption_t{np.format_float_positional(times[2], trim='-')}.h5", "absorption"),
    )["absorption"].evolution

    validate_tns_tno_compatibility(continued.latest_tns, continued.tno)
    assert continued.latest_tns.phys_dim_by_site == full.latest_tns.phys_dim_by_site
    assert continued.latest_tns.chi_by_bond == full.latest_tns.chi_by_bond
    for label, vals in full.measurements_by_label.items():
        np.testing.assert_allclose(continued.measurements_by_label[label], vals, atol=1e-11)
    for site, coeffs in full.schmidt_hist[1].items():
        np.testing.assert_allclose(continued.schmidt_hist[1][site], coeffs, atol=1e-10)

    active = sum(np.asarray(full.measurements_by_label[f"phys_dim_{D1}_{i}"]) > 1 for i in range(6))
    assert active[0] == 2 and active[-1] > 2
    expected_growth = []
    for step, length in enumerate(active[:-1]):
        occupied = full.measurements_by_label[f"fock_occ_bath_D1_{max(length - 1 - chain_growth.offset, 0)}"][step].real
        expected_growth.append(min(grow_step, 6 - length) if occupied > chain_growth.thresh else 0)
    np.testing.assert_array_equal(np.diff(active), expected_growth)
