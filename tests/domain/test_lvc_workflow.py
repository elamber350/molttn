from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from _molecules import METHYLENE_BLUE
from _system_helpers import D1, D2, NO_GROWTH, C, methylene_blue_coeffs, methylene_blue_config, physical_measurements, real_time, write_methylene_blue_coeffs

from molecular_systems import ChiProfile, plot_aie_run, run_lvc_aie
from molecular_systems.lvc import load_aie_resume_data, save_aie_outputs
from molecular_systems.lvc.network import SYS_SITE, build_initial_tns, resolve_network
from molecular_systems.lvc.results import save_aie_ckpt
from molecular_systems.lvc.workflow import _prepare_emission_initial_tns
from tests._dense_tree_helpers import dense_state_from_tns

pytestmark = pytest.mark.integration


def test_run_lvc_aie_all_modes_export_and_schmidt(tmp_path: Path) -> None:
    coeff_path = write_methylene_blue_coeffs(tmp_path / "bath.hdf5", chain_len=2)
    system, ttn_config = methylene_blue_config(
        chain_len=2,
        chi_prof_by_coord={"*": ChiProfile(chi_max=3, chi_min=2, center=0.0, sharpness=6.0)},
        fock_dim_prof_by_coord={"*": (3, 2), "D1": (4, 2)},
    )
    workflow = run_lvc_aie(
        system,
        ttn_config=ttn_config,
        **NO_GROWTH,
        bath_path=coeff_path,
        temp_K=0.0,
        evolve_times_by_mode={"absorption": [0.0, 0.6, 1.0], "imaginary": [0.0, 0.5, 1.0], "emission": [0.0, 1.0]},
        schmidt_times_by_mode={"absorption": [1.0], "imaginary": [0.5, 1.0], "emission": [1.0]},
    )
    assert set(workflow) == {"absorption", "imaginary", "emission"}
    abs_m = workflow["absorption"].evolution.measurements_by_label
    np.testing.assert_allclose(abs_m["S0"][0], 1.0, atol=1e-12)
    np.testing.assert_allclose(abs_m["D1"][0] + abs_m["D2"][0], 1.0, atol=1e-12)
    np.testing.assert_allclose(abs_m["S0"], 1.0, atol=1e-5)
    np.testing.assert_allclose(abs_m["D1"] + abs_m["D2"], 1.0, atol=1e-5)
    np.testing.assert_allclose(abs_m["norm"], np.sqrt(2.0), atol=1e-12)
    np.testing.assert_allclose(workflow["emission"].evolution.measurements_by_label["norm"], np.sqrt(2.0), atol=1e-12)

    paths = save_aie_outputs(workflow, tmp_path / "workflow")
    with h5py.File(paths["absorption_h5"], "r") as f:
        assert f["metadata/run_mode"].asstr()[()] == "absorption"
        assert f["metadata/fock_dim_prof_by_coord/D1"][()].tolist() == [4, 2]
        assert np.iscomplexobj(f["evolution/data/dcf"][()])
        np.testing.assert_allclose(f["evolution/data/times"][()], [0.0, 0.6, 1.0])
    with h5py.File(paths["imaginary_h5"], "r") as f:
        assert f["metadata/source_mode"].asstr()[()] == "absorption"
        np.testing.assert_allclose(f["evolution/data/schmidt_times"][()], [0.5, 1.0])
        for site in (f"{D1}_0", f"{D2}_0", f"{C}_0"):
            coeffs = f["evolution/data/schmidt_coeffs"][site][()]
            np.testing.assert_allclose(np.sum(coeffs * coeffs, axis=1), 1.0, atol=1e-12)
    with h5py.File(paths["emission_h5"], "r") as f:
        assert f["metadata/source_mode"].asstr()[()] == "imaginary"

    # Optional subsets: A->E without imaginary, and A->I without emission.
    ae = run_lvc_aie(system, ttn_config=ttn_config, **NO_GROWTH, bath_path=coeff_path, temp_K=0.0, evolve_times_by_mode=real_time() | real_time("emission"))
    assert set(ae) == {"absorption", "emission"} and ae["emission"].source_mode == "absorption"
    ai = run_lvc_aie(system, ttn_config=ttn_config, **NO_GROWTH, bath_path=coeff_path, temp_K=0.0, evolve_times_by_mode=real_time() | real_time("imaginary"))
    assert set(ai) == {"absorption", "imaginary"}


def test_ckpt_times_overwrite_callback_and_naming(tmp_path: Path) -> None:
    coeff_path = write_methylene_blue_coeffs(tmp_path / "bath.hdf5")
    modes = ("absorption", "imaginary", "emission")
    output_dir = tmp_path / "run"
    system, ttn_config = methylene_blue_config()
    calls: list[tuple[str, str, float, bool]] = []
    run_lvc_aie(
        system,
        ttn_config=ttn_config,
        **NO_GROWTH,
        bath_path=coeff_path,
        temp_K=0.0,
        evolve_times_by_mode={mode: [0.0, 0.5, 1.0, 1.5] for mode in modes},
        schmidt_times_by_mode={"absorption": [0.5, 1.5]},
        ckpt_times_by_mode={mode: [0.5, 1.0, 1.5] for mode in modes},
        ckpt_overwrite_by_mode={"absorption": False, "imaginary": True, "emission": True},
        output_dir=output_dir,
        backend="numpy",
        on_ckpt=lambda mode, path, time: calls.append((mode, path.name, time, path.exists())),
    )
    assert calls == [(mode, f"{mode}_t{time:g}.h5", time, True) for mode in modes for time in (0.5, 1.0, 1.5)]
    ckpt_names = {mode: sorted(path.name for path in (output_dir / mode).glob(f"{mode}_t*.h5")) for mode in modes}
    assert ckpt_names == {"absorption": ["absorption_t0.5.h5", "absorption_t1.5.h5", "absorption_t1.h5"], "imaginary": ["imaginary_t1.5.h5"], "emission": ["emission_t1.5.h5"]}
    with h5py.File(output_dir / "absorption" / "absorption_t0.5.h5", "r") as f:
        np.testing.assert_allclose(f["evolution/data/schmidt_times"][()], [0.5])

    src = tmp_path / "dummy.h5"
    src.write_bytes(b"data")
    for time, suffix in ((5000.0, "5000"), (1e-5, "0.00001"), (1000001.0, "1000001")):
        ckpt = save_aie_ckpt(src, time)
        assert ckpt.name == f"dummy_t{suffix}.h5" and float(ckpt.stem.removeprefix("dummy_t")) == time


def test_write_times_atomic_failure_and_crash_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from molecular_systems.lvc import results

    coeff_path = write_methylene_blue_coeffs(tmp_path / "bath.hdf5")
    system, ttn_config = methylene_blue_config()
    options = dict(bath_path=coeff_path, temp_K=0.0, evolve_times_by_mode=real_time(final_time=3.0), backend="numpy", **NO_GROWTH)
    expected = run_lvc_aie(system, ttn_config=ttn_config, **options)["absorption"].evolution

    # Stale datasets are replaced on write_times, and crashing mid-run can be resumed identically.
    run_dir = tmp_path / "run"
    h5_path = run_dir / "absorption" / "absorption.h5"
    h5_path.parent.mkdir(parents=True)
    with h5py.File(h5_path, "w") as f:
        f.create_group("evolution/data").create_dataset("stale_measurement", data=np.zeros(5))

    def crash_on_second_write(path, sys_arg, **kwargs):
        with h5py.File(path, "r") as f:
            assert "stale_measurement" not in f["evolution/data"]
            if float(f["evolution/data/times"][-1]) == 2.0:
                raise KeyboardInterrupt
        return {}

    monkeypatch.setattr("molecular_systems.lvc.workflow.plot_aie_run", crash_on_second_write)
    with pytest.raises(KeyboardInterrupt):
        run_lvc_aie(system, ttn_config=ttn_config, **options, write_times_by_mode={"absorption": [1.0, 2.0]}, output_dir=run_dir)

    monkeypatch.setattr("molecular_systems.lvc.workflow.plot_aie_run", lambda *args, **kwargs: {})
    resumed = run_lvc_aie(system, ttn_config=ttn_config, **options, resume_from=(h5_path, "absorption"))["absorption"].evolution
    np.testing.assert_allclose(resumed.times, [0.0, 1.0, 2.0, 3.0])
    for label, vals in physical_measurements(expected).items():
        np.testing.assert_allclose(resumed.measurements_by_label[label], vals, atol=1e-12)

    # Atomic write: an OSError on the second write leaves the first saved snapshot intact with no .tmp leftovers.
    orig_save = results.save_evolution_run
    count = 0

    def fail_second(*args, **kwargs):
        nonlocal count
        count += 1
        orig_save(*args, **kwargs)
        if count == 2:
            raise OSError("disk full")

    monkeypatch.setattr(results, "save_evolution_run", fail_second)
    fail_dir = tmp_path / "fail_run"
    with pytest.raises(OSError, match="disk full"):
        run_lvc_aie(
            system,
            ttn_config=ttn_config,
            **NO_GROWTH,
            bath_path=coeff_path,
            temp_K=0.0,
            evolve_times_by_mode=real_time(final_time=2.0),
            write_times_by_mode={"absorption": [1.0]},
            output_dir=fail_dir,
        )
    with h5py.File(fail_dir / "absorption" / "absorption.h5", "r") as f:
        assert float(f["evolution/data/times"][-1]) == 1.0
    assert not list((fail_dir / "absorption").glob(".*.tmp"))


def test_resume_within_and_across_modes_and_validation(tmp_path: Path) -> None:
    coeff_path = write_methylene_blue_coeffs(tmp_path / "bath.hdf5")
    system, ttn_config = methylene_blue_config()
    opts = dict(ttn_config=ttn_config, **NO_GROWTH, bath_path=coeff_path, temp_K=0.0, backend="numpy")

    first = run_lvc_aie(
        system,
        **opts,
        evolve_times_by_mode={"absorption": [0.0, 1.0], "imaginary": [0.0, 0.5, 1.0], "emission": [0.0, 1.0]},
        schmidt_times_by_mode={"absorption": [1.0], "imaginary": [0.5, 1.0], "emission": [1.0]},
    )
    saved = save_aie_outputs(first, tmp_path / "first")

    # Resume imaginary & emission without replaying prior modes.
    res_imag = run_lvc_aie(
        system,
        **opts,
        evolve_times_by_mode={"absorption": [0.0, 1.0], "imaginary": [0.0, 0.5, 1.0, 1.5]},
        schmidt_times_by_mode={"imaginary": [0.5, 1.0, 1.5]},
        resume_from=(saved["imaginary_h5"], "imaginary"),
    )
    assert set(res_imag) == {"imaginary"} and res_imag["imaginary"].source_mode == "absorption"
    np.testing.assert_allclose(res_imag["imaginary"].evolution.times, [0.0, 0.5, 1.0, 1.5])

    res_emi = run_lvc_aie(
        system, **opts, evolve_times_by_mode={"absorption": [0.0, 1.0], "emission": [0.0, 1.0, 2.0]}, resume_from=(saved["emission_h5"], "emission")
    )
    assert set(res_emi) == {"emission"} and res_emi["emission"].source_mode == "imaginary"
    np.testing.assert_allclose(res_emi["emission"].evolution.times, [0.0, 1.0, 2.0])

    # Start imaginary directly from a saved absorption file.
    from_abs = run_lvc_aie(system, **opts, evolve_times_by_mode={"absorption": [0.0, 3.0], "imaginary": [0.0, 0.5, 1.0]}, resume_from=(saved["absorption_h5"], "imaginary"))
    assert set(from_abs) == {"imaginary"}
    for label in system.population_labels:
        np.testing.assert_allclose(from_abs["imaginary"].evolution.measurements_by_label[label], first["imaginary"].evolution.measurements_by_label[label])

    # Validation guards.
    with pytest.raises(ValueError, match="HDF5 file, not a directory"):
        load_aie_resume_data(tmp_path / "first")
    with pytest.raises(ValueError, match="output_dir"):
        run_lvc_aie(system, **opts, evolve_times_by_mode=real_time(), ckpt_times_by_mode={"absorption": [1.0]})
    with pytest.raises(ValueError, match="output_dir"):
        run_lvc_aie(system, **opts, evolve_times_by_mode=real_time(), write_times_by_mode={"absorption": [1.0]})
    for evolve_times, resume_from, msg in (
        ({"imaginary": [0.0, 1.0]}, (saved["absorption_h5"], "absorption"), "must contain 'absorption' times"),
        (real_time() | {"imaginary": [0.0, 1.0]}, (saved["imaginary_h5"], "absorption"), "Cannot start absorption from a saved imaginary run"),
        ({"imaginary": [0.0, 1.0]}, (saved["absorption_h5"], "relaxation"), "resume_from mode must be one of"),
        ({"imaginary": [0.0, 1.0]}, saved["absorption_h5"], r"\(path, mode\) pair"),
    ):
        with pytest.raises(ValueError, match=msg):
            run_lvc_aie(system, **opts, evolve_times_by_mode=evolve_times, resume_from=resume_from)


def test_prepare_emission_initial_tns_normalizes_entangled_branches() -> None:
    system, ttn_config = methylene_blue_config(dipoles=(1.5, -0.5))
    source = build_initial_tns(resolve_network(system, methylene_blue_coeffs(), ttn_config=ttn_config))
    source.site_tensors[SYS_SITE] = np.array([[1.0, 2.0, 3.0], [2j, 1j, -2j]], dtype=np.complex128).reshape(1, 2, 1, 1, 3)
    source.site_tensors[f"{D1}_0"] = np.diag([2.0, 3.0]).astype(np.complex128)
    expected = dense_state_from_tns(source).reshape(3, -1)
    expected[0] = 1.5 * expected[1] - 0.5 * expected[2]
    expected[0] /= np.linalg.norm(expected[0])
    expected[1:] /= np.linalg.norm(expected[1:])

    prepared = _prepare_emission_initial_tns(system, source)
    assert prepared is source
    actual = dense_state_from_tns(prepared).reshape(3, -1)
    np.testing.assert_allclose(actual, expected)
    assert np.linalg.norm(actual[0]) == pytest.approx(1.0) and np.linalg.norm(actual[1:]) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="zero"):
        s0, t0 = methylene_blue_config(dipoles=(0.0, 0.0))
        build_initial_tns(resolve_network(s0, methylene_blue_coeffs(), ttn_config=t0))
    zero_door = build_initial_tns(resolve_network(system, methylene_blue_coeffs(), ttn_config=ttn_config))
    zero_door.site_tensors[SYS_SITE][0, 0, 0, 0, :] = [1.0, 1.0, 3.0]
    with pytest.raises(ValueError, match="zero"):
        _prepare_emission_initial_tns(system, zero_door)


def test_plot_aie_run_postprocess_smoke(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    coeff_path = write_methylene_blue_coeffs(tmp_path / "bath.hdf5", chain_len=2)
    system, ttn_config = methylene_blue_config(chain_len=2)
    workflow = run_lvc_aie(system, ttn_config=ttn_config, **NO_GROWTH, bath_path=coeff_path, temp_K=0.0, evolve_times_by_mode=real_time(), schmidt_times_by_mode={"absorption": [1.0]})
    output_paths = save_aie_outputs(workflow, tmp_path / "workflow")
    plot_paths = plot_aie_run(output_paths["absorption_h5"], METHYLENE_BLUE, output_dir=tmp_path / "plots")
    for key in ("fock_occ_png", "fock_edge_png", "populations_png", "coherences_png", "spectrum_png", "schmidt_png"):
        assert plot_paths[key].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
