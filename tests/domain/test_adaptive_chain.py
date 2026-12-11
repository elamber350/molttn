from dataclasses import replace

import h5py
import numpy as np
import pytest
from _system_helpers import CHAIN_GROWTH, D1, FOCK_GROWTH, methylene_blue_coeffs, methylene_blue_config, physical_measurements, write_methylene_blue_coeffs

from chain_mapping import ChainCoeffs
from molecular_systems import ChiProfile, run_lvc_aie
from molecular_systems.bath_chains.adaptive import initial_chain_fock_dims, initial_chain_lengths, make_chain_grow_hook
from molecular_systems.bath_chains.branch import ChainBranch
from molecular_systems.lvc import network
from treetn.networks import tno_tensors_equal, validate_tns_tno_compatibility

pytestmark = pytest.mark.integration


def _branch(anchor, fock_dims, lrc_profs=()):
    n = max([len(fock_dims), *(len(p) for p in lrc_profs)])
    coeffs = ChainCoeffs(anchor, np.zeros(n), np.zeros(n), tuple(lrc_profs), lrc_coords=tuple(f"c{i}" for i in range(len(lrc_profs))), temp_K=0.0)
    return ChainBranch(coeffs, "sys", fock_dims=fock_dims, chi_dims=(2,) * len(fock_dims))


def _config(chain_len):
    return methylene_blue_config(chain_len=chain_len, chi_prof_by_coord={"*": ChiProfile(chi_max=4, chi_min=4, center=0.0, sharpness=6.0)})


def _growth(**changes):
    return replace(CHAIN_GROWTH, lrc_tail_tol=None, **changes)


def test_initial_chain_lengths_and_fock_dims():
    lrc_prof = np.array([1.0, 0.1, 0.01, 0.001, 0, 0, 0, 0, 5.0])
    branches = (_branch("local", (2,) * 8), _branch("lrc", (2,) * 8, [lrc_prof]), _branch("zero", (2,) * 8, [np.zeros(8)]), _branch("short", (2,) * 3))
    assert initial_chain_lengths(branches, chain_init_len=1, lrc_tail_tol=1e-3) == {"local": 1, "lrc": 2, "zero": 1, "short": 1}
    assert initial_chain_lengths(branches, chain_init_len=5, lrc_tail_tol=1e-7) == {"local": 5, "lrc": 5, "zero": 5, "short": 3}
    assert initial_chain_lengths(branches, chain_init_len=1, lrc_tail_tol=None)["lrc"] == 1

    # Boundary tolerances & scaling by coordinate total weight.
    multi = (_branch("lrc", (2,) * 6, [np.array([1, 1, 1, 1, 0, 0]), np.array([0, 1, 0, 1, 0, 0])]),)
    for tol, expected in ((1, 1), (0.5, 2), (0, 4)):
        assert initial_chain_lengths(multi, chain_init_len=1, lrc_tail_tol=tol) == {"lrc": expected}
    anchor = ChainBranch(ChainCoeffs("c0", np.zeros(4), np.array([3.0, 0, 0, 0]), temp_K=0.0), "sys", fock_dims=(2,) * 4, chi_dims=(2,) * 4)
    assert initial_chain_lengths((anchor, _branch("lrc", (2,) * 4, [np.full(4, 0.1)])), chain_init_len=1, lrc_tail_tol=3e-3) == {"c0": 1, "lrc": 2}

    branch = _branch("Qx", (5, 3, 2))
    assert initial_chain_fock_dims((branch,), {"Qx": 1}) == {"bath_Qx_0": 5, "bath_Qx_1": 1, "bath_Qx_2": 1}
    assert initial_chain_fock_dims((branch,), {"Qx": 3}) == {"bath_Qx_0": 5, "bath_Qx_1": 3, "bath_Qx_2": 2}
    with pytest.raises(ValueError, match="Inactive sites on branch Qx need Fock dimensions of at least two"):
        initial_chain_fock_dims((_branch("Qx", (2, 1)),), {"Qx": 1})


def test_chain_grow_hook_offset_and_batching():
    (system, ttn_config), bath = _config(6), methylene_blue_coeffs(chain_len=6)
    net = network.resolve_network(system, bath, ttn_config=ttn_config)
    factories = network.bath_tno_factories(net)
    req_chi = network.build_requested_chi(net)

    # Offset selects which active site is monitored.
    for offset, expected_active in ((0, 3), (2, 4), (5, 4)):
        dims = initial_chain_fock_dims(net.branches, {b.anchor: 3 for b in net.branches})
        tns = network.build_initial_tns(net, phys_dim_by_site=dims)
        tno = network.build_tno(net, phys_dim_by_site=tns.phys_dim_by_site)
        measurements = {f"fock_occ_{b.sites[i]}": float(i == 0) for b in net.branches for i in range(6)}
        grow = make_chain_grow_hook(net.branches, factories, _growth(thresh=1e-4, step=1, offset=offset), requested_chi_by_bond=req_chi)
        assert grow(tns, tno, measurements) is (expected_active > 3)
        assert all(sum(tns.phys_dim_by_site[s] > 1 for s in b.sites) == expected_active for b in net.branches)

    # Per-branch strict threshold, multi-site batching, capping, and zero-padded state preservation.
    for grow_step in (1, 3, 10):
        dims = initial_chain_fock_dims(net.branches, {b.anchor: 2 for b in net.branches})
        tns = network.build_initial_tns(net, phys_dim_by_site=dims)
        tno = network.build_tno(net, phys_dim_by_site=tns.phys_dim_by_site)
        original = tns.copy()
        measurements = {f"fock_occ_{b.sites[i]}": (0.2 if j == 0 else 0.1) for j, b in enumerate(net.branches) for i in range(6)}
        grow = make_chain_grow_hook(net.branches, factories, _growth(thresh=0.1, step=grow_step, offset=0), requested_chi_by_bond=req_chi)
        assert grow(tns, tno, measurements)
        for j, b in enumerate(net.branches):
            active = min(2 + grow_step, 6) if j == 0 else 2
            assert [tns.phys_dim_by_site[s] for s in b.sites] == [2] * active + [1] * (6 - active)
            for s in b.sites:
                assert tno_tensors_equal(tno.site_tensors[s], factories[s](tns.phys_dim_by_site[s]))
        for site, old in original.site_tensors.items():
            new = tns.site_tensors[site]
            np.testing.assert_array_equal(new, np.pad(old, [(0, n - o) for o, n in zip(old.shape, new.shape)]))
        validate_tns_tno_compatibility(tns, tno)
        for _ in range(4):
            grow(tns, tno, measurements)
        assert not grow(tns, tno, measurements)


def test_inactive_sites_are_exactly_decoupled(tmp_path):
    path = write_methylene_blue_coeffs(tmp_path / "coeffs.h5", chain_len=6)
    options = dict(bath_path=path, temp_K=0, backend="numpy", evolve_times_by_mode={"absorption": np.linspace(0, 0.5, 6)}, fock_growth=None)
    system, ttn_config = _config(6)
    grown = run_lvc_aie(system, ttn_config=ttn_config, chain_growth=_growth(init_len=2, thresh=0.999), **options)["absorption"].evolution
    system, ttn_config = _config(2)
    short = run_lvc_aie(system, ttn_config=ttn_config, chain_growth=None, **options)["absorption"].evolution
    assert grown.latest_tns.phys_dim_by_site[f"{D1}_2"] == 1
    for label, vals in physical_measurements(short).items():
        np.testing.assert_allclose(grown.measurements_by_label[label], vals, atol=1e-12)


@pytest.mark.parametrize("grow_step", [1, 3])
def test_grow_matches_across_checkpoint_resume(tmp_path, grow_step):
    path = write_methylene_blue_coeffs(tmp_path / "coeffs.h5", chain_len=6)
    system, ttn_config = _config(6)
    chain_growth = _growth(init_len=2, thresh=1e-12, offset=1, step=grow_step)
    times = np.linspace(0, 0.3, 7)
    options = dict(
        bath_path=path,
        temp_K=0,
        backend="numpy",
        schmidt_times_by_mode={"absorption": times[1:]},
        chain_growth=chain_growth,
        fock_growth=replace(FOCK_GROWTH, thresh=1e-10),
    )
    full = run_lvc_aie(
        system,
        ttn_config=ttn_config,
        **options,
        evolve_times_by_mode={"absorption": times},
        ckpt_times_by_mode={"absorption": [times[2]]},
        write_times_by_mode={"absorption": times[1:]},
        output_dir=tmp_path / "out",
    )["absorption"].evolution
    ckpt = tmp_path / "out" / "absorption" / f"absorption_t{np.format_float_positional(times[2], trim='-')}.h5"
    with h5py.File(ckpt, "r") as f:
        assert f["metadata/chain_growth/step"][()] == grow_step
    continued = run_lvc_aie(system, ttn_config=ttn_config, **options, evolve_times_by_mode={"absorption": times}, resume_from=(ckpt, "absorption"))["absorption"].evolution

    validate_tns_tno_compatibility(continued.latest_tns, continued.tno)
    assert continued.latest_tns.phys_dim_by_site == full.latest_tns.phys_dim_by_site
    assert continued.latest_tns.chi_by_bond == full.latest_tns.chi_by_bond
    for label, vals in physical_measurements(full).items():
        np.testing.assert_allclose(continued.measurements_by_label[label], vals, atol=1e-11)
    for site, coeffs in full.schmidt_hist[1].items():
        np.testing.assert_allclose(continued.schmidt_hist[1][site], coeffs, atol=1e-10)

    active = sum(np.asarray(full.measurements_by_label[f"phys_dim_{D1}_{i}"]) > 1 for i in range(6))
    assert active[0] == 2 and active[-1] > 2
    expected_growth = [
        min(grow_step, 6 - length) if full.measurements_by_label[f"fock_occ_bath_D1_{max(length - 1 - chain_growth.offset, 0)}"][step].real > chain_growth.thresh else 0
        for step, length in enumerate(active[:-1])
    ]
    np.testing.assert_array_equal(np.diff(active), expected_growth)
