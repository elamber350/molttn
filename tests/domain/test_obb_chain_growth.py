import h5py
import numpy as np
import pytest
from _system_helpers import D1, methylene_blue_coeffs, methylene_blue_config, physical_measurements, write_methylene_blue_coeffs

from molecular_systems import ChainGrowth, ChiProfile, build_initial_tns, build_tno, resolve_network, run_lvc_aie
from molecular_systems.bath_chains.obb import backbone_site
from molecular_systems.lvc.network import build_requested_chi
from treetn.networks import BandedTensor, validate_tns_tno_compatibility

pytestmark = pytest.mark.integration


def _config(chain_len, obb_dim=None, obb_len=4):
    obb = {} if obb_dim is None else dict(obb_len_by_coord={"*": obb_len}, obb_dim_prof_by_coord=obb_dim if isinstance(obb_dim, dict) else {"*": obb_dim})
    return methylene_blue_config(chain_len=chain_len, fock_dim_prof_by_coord={"*": (3,)}, chi_prof_by_coord={"*": ChiProfile(chi_max=4, chi_min=4, center=0.0, sharpness=6.0)}, **obb)


def _run(path, chain_len, *, chain_growth, obb_dim, times=np.linspace(0, 1.0, 11)):
    system, ttn_config = _config(chain_len, obb_dim)
    return run_lvc_aie(
        system, path, ttn_config=ttn_config, temp_K=0.0, backend="numpy", evolve_times_by_mode={"absorption": times}, fock_growth=None, chain_growth=chain_growth
    )["absorption"].evolution


def test_obb_inactive_tail_matches_short_chain(tmp_path):
    path = write_methylene_blue_coeffs(tmp_path / "coeffs.h5", chain_len=6)
    grown = _run(path, 6, chain_growth=ChainGrowth(init_len=2, lrc_tail_tol=None, thresh=0.999, offset=0, step=1), obb_dim=8)
    short = _run(path, 2, chain_growth=None, obb_dim=8)
    assert grown.latest_tns.phys_dim_by_site[f"{D1}_2"] == 1
    for label, vals in physical_measurements(short).items():
        np.testing.assert_allclose(grown.measurements_by_label[label], vals, atol=1e-12)


def test_obb_chain_growth_matches_plain_growth(tmp_path):
    path = write_methylene_blue_coeffs(tmp_path / "coeffs.h5", chain_len=6)
    growth = ChainGrowth(init_len=1, lrc_tail_tol=None, thresh=1e-10, offset=0, step=1)
    plain = _run(path, 6, chain_growth=growth, obb_dim=None)
    split = _run(path, 6, chain_growth=growth, obb_dim=8)
    validate_tns_tno_compatibility(split.latest_tns, split.tno)
    assert split.latest_tns.phys_dim_by_site == {**split.latest_tns.phys_dim_by_site, **plain.latest_tns.phys_dim_by_site}
    assert sum(d > 1 for s, d in plain.latest_tns.phys_dim_by_site.items() if s.startswith(D1)) > 1
    for label, vals in physical_measurements(plain).items():
        np.testing.assert_allclose(split.measurements_by_label[label], vals, atol=1e-6)


def test_obb_dim_profiles_and_network_resolution():
    taper = ChiProfile(chi_max=64, chi_min=16, center=0.0, sharpness=3.0)
    _, config = methylene_blue_config(obb_len_by_coord={"*": 500, "D1_D2": 3}, obb_dim_prof_by_coord={"D1": ((0, 128), (20, 64), (61, 40)), "D2": taper, "*": 8})
    sites = tuple(f"s{i}" for i in range(100))
    steps = config.obb_dim_by_site("D1", sites)
    assert len(steps) == 100 and [steps[f"s{i}"] for i in (0, 19, 20, 60, 61, 99)] == [128, 128, 64, 64, 40, 40]
    assert list(config.obb_dim_by_site("D2", sites).values()) == taper.dims(100)
    assert config.obb_dim_by_site("D1_D2", sites) == {"s0": 8, "s1": 8, "s2": 8}

    for bad in (((1, 8),), ((0, 8), (0, 4)), (), 0):
        with pytest.raises(ValueError):
            methylene_blue_config(obb_len_by_coord={"*": 2}, obb_dim_prof_by_coord={"*": bad})
    system, bad_cfg = methylene_blue_config(obb_len_by_coord={"D1": 2}, obb_dim_prof_by_coord={"D2": 4})
    with pytest.raises(ValueError, match="obb_dim_prof_by_coord must set"):
        bad_cfg.validate(system)

    system, ttn_config = _config(chain_len=4, obb_dim=2, obb_len=2)
    net = resolve_network(system, methylene_blue_coeffs(chain_len=4), ttn_config=ttn_config)
    assert net.obb_layout is not None and backbone_site(f"{D1}_0") in net.topology.sites and backbone_site(f"{D1}_2") not in net.topology.sites
    validate_tns_tno_compatibility(build_initial_tns(net), build_tno(net))
    assert build_requested_chi(net)[(backbone_site(f"{D1}_0"), f"{D1}_0")] == 2


def test_obb_leaf_bonds_follow_steps_and_resume_raises_obb_dim(tmp_path):
    path = write_methylene_blue_coeffs(tmp_path / "coeffs.h5", chain_len=6)
    system, small = _config(6, 2)
    _, large = _config(6, {"D1": ((0, 3), (2, 2)), "*": 2})
    times = np.linspace(0, 1.0, 11)
    common = dict(temp_K=0.0, backend="numpy", fock_growth=None, chain_growth=None, evolve_times_by_mode={"absorption": times})
    run_lvc_aie(system, path, ttn_config=small, **common, ckpt_times_by_mode={"absorption": [times[5]]}, output_dir=tmp_path / "out")
    ckpt = tmp_path / "out" / "absorption" / f"absorption_t{np.format_float_positional(times[5], trim='-')}.h5"
    evo = run_lvc_aie(system, path, ttn_config=large, **common, resume_from=(ckpt, "absorption"))["absorption"].evolution
    validate_tns_tno_compatibility(evo.latest_tns, evo.tno)
    assert {i: evo.latest_tns.chi_by_bond[(backbone_site(f"{D1}_{i}"), f"{D1}_{i}")] for i in range(4)} == {0: 3, 1: 3, 2: 2, 3: 2}
    others = {site: chi for (parent, site), chi in evo.latest_tns.chi_by_bond.items() if parent == backbone_site(site) and site not in {f"{D1}_{i}" for i in range(4)}}
    assert len(others) == 8 and set(others.values()) == {2}


def test_obb_leaves_are_banded_and_dense_checkpoints_resume(tmp_path):
    path = write_methylene_blue_coeffs(tmp_path / "coeffs.h5", chain_len=6)
    system, ttn_config = _config(6, 3)
    times = np.linspace(0, 1.0, 11)
    common = dict(temp_K=0.0, backend="numpy", fock_growth=None, chain_growth=None, evolve_times_by_mode={"absorption": times})
    full = run_lvc_aie(system, path, ttn_config=ttn_config, **common, ckpt_times_by_mode={"absorption": [times[5]]}, output_dir=tmp_path / "out")["absorption"].evolution
    assert isinstance(full.tno.site_tensors[f"{D1}_0"], BandedTensor)

    ckpt = tmp_path / "out" / "absorption" / f"absorption_t{np.format_float_positional(times[5], trim='-')}.h5"
    with h5py.File(ckpt, "a") as f:
        names = []
        f.visititems(lambda name, obj: names.append(name) if isinstance(obj, h5py.Dataset) and "banded_offsets" in obj.attrs else None)
        assert names
        for name in names:
            site, dense = f[name].attrs["site"], BandedTensor(f[name][()], tuple(f[name].attrs["banded_offsets"])).todense()
            del f[name]
            f.create_dataset(name, data=dense).attrs["site"] = site
    resumed = run_lvc_aie(system, path, ttn_config=ttn_config, **common, resume_from=(ckpt, "absorption"))["absorption"].evolution
    assert isinstance(resumed.tno.site_tensors[f"{D1}_0"], BandedTensor)
    for label, vals in physical_measurements(full).items():
        np.testing.assert_allclose(resumed.measurements_by_label[label][-1], vals[-1], atol=1e-12)
