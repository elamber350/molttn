from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.integration

h5py = pytest.importorskip("h5py")
pytest.importorskip("matplotlib")

from _system_helpers import D1, D2, NO_GROWTH, C, methylene_blue_config, real_time, write_methylene_blue_coeffs

from molecular_systems import ChiProfile, plot_aie_run, run_lvc_aie
from molecular_systems.lvc import save_aie_outputs
from molecular_systems.lvc.results import save_aie_ckpt
from _molecules import METHYLENE_BLUE
from molecular_systems.lvc.plotting.spectrum import compute_spectrum


def test_run_lvc_aie_absorption_is_pure_simulation_and_data_export_is_explicit(tmp_path: Path) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    system, ttn_config = methylene_blue_config()

    workflow = run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH, bath_path=coeff_path, temp_K=0.0, evolve_times_by_mode=real_time(), schmidt_times_by_mode={"absorption": [1.0]}
    )
    result = workflow["absorption"]
    measurements = result.evolution.measurements_by_label
    np.testing.assert_allclose(measurements["S0"], 1.0, atol=1e-12)
    np.testing.assert_allclose(measurements["D1"] + measurements["D2"], 1.0, atol=1e-12)
    np.testing.assert_allclose(measurements["norm"], np.sqrt(2.0), atol=1e-12)

    assert result.run_mode == "absorption"
    assert result.model_name == "methylene_blue"
    assert result.bath_path == coeff_path.resolve()
    assert result.evolution.schmidt_hist is not None
    schmidt_times, schmidt_coeffs = result.evolution.schmidt_hist
    np.testing.assert_allclose(schmidt_times, np.array([1.0]))
    assert set(schmidt_coeffs) == {f"{D1}_0", f"{D2}_0", f"{C}_0"}
    assert {"dcf", "dcf_D1", "dcf_D2", "S0", "D1", "D2", "fock_occ_bath_D1_0"}.issubset(result.evolution.measurements_by_label)

    output_paths = save_aie_outputs(workflow, tmp_path / "workflow")
    assert set(output_paths) == {"output_dir", "info_txt", "absorption_run_dir", "absorption_h5", "absorption_info_txt"}
    assert output_paths["absorption_h5"].exists()
    assert output_paths["info_txt"].exists()

    with h5py.File(output_paths["absorption_h5"], "r") as h5_file:
        assert "evolution" in h5_file
        assert "metadata" in h5_file
        assert "tno" in h5_file["evolution"]
        assert "times" in h5_file["evolution/data"]
        assert "dcf" in h5_file["evolution/data"]
        assert np.iscomplexobj(h5_file["evolution/data"]["dcf"][()])
        run_mode = h5_file["metadata"]["run_mode"]
        assert run_mode.asstr()[()] == "absorption"
        string_info = h5py.check_string_dtype(run_mode.dtype)
        assert string_info is not None
        assert string_info.encoding == "utf-8"
        assert string_info.length is None
        assert "spectrum_center_energy" not in h5_file["metadata"]
        assert "energy_ref" in h5_file["metadata"]
        np.testing.assert_allclose(h5_file["evolution/data"]["schmidt_times"][()], np.array([1.0]))
        assert set(h5_file["evolution/data"]["schmidt_coeffs"].keys()) == set(schmidt_coeffs)
        ckpt = h5_file["evolution"]
        assert h5_file["metadata"]["model"].asstr()[()] == "methylene_blue"
        assert np.isclose(float(ckpt["data/times"][-1]), 1.0)
        assert ckpt["data/times"].size == 2
        assert "latest_tns" in ckpt
        assert "tno" in ckpt

    info_text = output_paths["absorption_info_txt"].read_text(encoding="utf-8")
    assert "\nmetadata:\n" in info_text
    workflow_info_text = output_paths["info_txt"].read_text(encoding="utf-8")
    assert f"output_dir: {tmp_path / 'workflow'}" in workflow_info_text
    assert "bath_path:" in workflow_info_text
    assert "absorption_h5:" in workflow_info_text


def test_save_aie_outputs_keeps_per_site_occs_and_fock_metadata(tmp_path: Path) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path, chain_len=3)
    system, ttn_config = methylene_blue_config(
        chain_len=3,
        chi_prof_by_coord={"*": ChiProfile(chi_max=3, chi_min=2, center=0.0, sharpness=6.0)},
        fock_dim_prof_by_coord={"*": (3, 2), "D1": (4, 2)},
    )

    workflow = run_lvc_aie(system, ttn_config=ttn_config, **NO_GROWTH, bath_path=coeff_path, temp_K=0.0, evolve_times_by_mode=real_time())
    output_paths = save_aie_outputs(workflow, tmp_path / "workflow")

    with h5py.File(output_paths["absorption_h5"], "r") as h5_file:
        data = h5_file["evolution/data"]
        metadata = h5_file["metadata"]
        assert data["fock_occ_bath_D1_0"].shape == (2,)
        assert data["fock_occ_bath_D1_1"].shape == (2,)
        assert metadata["model"].asstr()[()] == "methylene_blue"
        assert metadata["fock_dim_prof_by_coord"]["*"][()].tolist() == [3, 2]
        assert metadata["fock_dim_prof_by_coord"]["D1"][()].tolist() == [4, 2]
        assert metadata["chi_prof_by_coord"]["*"]["chi_max"][()] == 3
        assert metadata["chi_prof_by_coord"]["*"]["chi_min"][()] == 2
        assert np.isclose(float(metadata["chi_prof_by_coord"]["*"]["center"][()]), 0.0)
        assert np.isclose(float(metadata["chi_prof_by_coord"]["*"]["sharpness"][()]), 6.0)


def test_run_lvc_aie_records_schmidt_via_generic_evolution_hook_and_exports_timeseries(tmp_path: Path) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path, chain_len=2)
    system, ttn_config = methylene_blue_config(chain_len=2)

    workflow = run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH,
        bath_path=coeff_path,
        temp_K=0.0,
        evolve_times_by_mode=real_time(final_time=3.0),
        schmidt_times_by_mode={"absorption": [1.0, 3.0]},
    )
    result = workflow["absorption"]

    assert result.evolution.schmidt_hist is not None
    schmidt_times, schmidt_coeffs = result.evolution.schmidt_hist
    np.testing.assert_allclose(schmidt_times, np.array([1.0, 3.0]))
    assert set(schmidt_coeffs) == {f"{prefix}_{i}" for prefix in (D1, D2, C) for i in range(2)}

    output_paths = save_aie_outputs(workflow, tmp_path / "workflow")
    with h5py.File(output_paths["absorption_h5"], "r") as h5_file:
        data = h5_file["evolution/data"]
        np.testing.assert_allclose(data["schmidt_times"][()], np.array([1.0, 3.0]))
        assert set(data["schmidt_coeffs"].keys()) == set(schmidt_coeffs)


def test_run_lvc_aie_absorption_resume_merges_prev_output(tmp_path: Path) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    system, ttn_config = methylene_blue_config()

    first_workflow = run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH,
        bath_path=coeff_path,
        temp_K=0.0,
        evolve_times_by_mode=real_time(final_time=1.0),
        schmidt_times_by_mode={"absorption": [1.0]},
    )
    first_paths = save_aie_outputs(first_workflow, tmp_path / "first")

    with h5py.File(first_paths["absorption_h5"], "r") as h5_file:
        first_times = h5_file["evolution/data"]["times"][()]
        first_dcf = h5_file["evolution/data"]["dcf"][()]
        np.testing.assert_allclose(first_times, [0.0, 1.0])
        assert "tno" in h5_file["evolution"]

    resumed_workflow = run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH,
        bath_path=coeff_path,
        temp_K=0.0,
        evolve_times_by_mode=real_time(final_time=2.0),
        schmidt_times_by_mode={"absorption": [1.0, 2.0]},
        resume_from=(first_paths["absorption_h5"], "absorption"),
    )
    resumed_result = resumed_workflow["absorption"]

    assert resumed_result.resume_from == first_paths["absorption_h5"].resolve()
    np.testing.assert_allclose(resumed_result.evolution.times, [0.0, 1.0, 2.0])

    resumed_paths = save_aie_outputs(resumed_workflow, tmp_path / "resumed")
    with h5py.File(resumed_paths["absorption_h5"], "r") as h5_file:
        data = h5_file["evolution/data"]
        metadata = h5_file["metadata"]
        np.testing.assert_allclose(data["times"][()], [0.0, 1.0, 2.0])
        np.testing.assert_allclose(data["dcf"][()][:2], first_dcf)
        np.testing.assert_allclose(data["schmidt_times"][()], [1.0, 2.0])
        assert metadata["resume_from"].asstr()[()] == str(first_paths["absorption_h5"].resolve())
        ckpt = h5_file["evolution"]
        assert np.isclose(float(ckpt["data/times"][-1]), 2.0)
        assert ckpt["data/times"].size == 3


def test_ckpt_times_keep_snapshots_beside_the_current_file(tmp_path: Path) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    modes = ("absorption", "imaginary", "emission")
    output_dir = tmp_path / "run"
    system, ttn_config = methylene_blue_config()
    run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH,
        bath_path=coeff_path,
        temp_K=0.0,
        evolve_times_by_mode={mode: [0.0, 0.5, 1.0, 1.5] for mode in modes},
        schmidt_times_by_mode={"absorption": [0.5, 1.0, 1.5]},
        ckpt_times_by_mode={mode: [0.5, 1.5] for mode in modes},
        output_dir=output_dir,
        backend="numpy",
    )
    for mode in modes:
        for name, last_time in ((f"{mode}.h5", 1.5), (f"{mode}_t0.5.h5", 0.5), (f"{mode}_t1.5.h5", 1.5)):
            with h5py.File(output_dir / mode / name, "r") as h5_file:
                assert h5_file["metadata"]["run_mode"].asstr()[()] == mode
                assert "latest_tns" in h5_file["evolution"] and "tno" in h5_file["evolution"]
                np.testing.assert_allclose(h5_file["evolution/data/times"][-1], last_time)
        assert not (output_dir / mode / f"{mode}_t1.0.h5").exists()
        assert not list((output_dir / mode).glob(".*.tmp"))
    with h5py.File(output_dir / "absorption" / "absorption_t0.5.h5", "r") as h5_file:
        np.testing.assert_allclose(h5_file["evolution/data/schmidt_times"][()], [0.5])


def test_ckpt_overwrite_keeps_only_the_latest_snapshot_for_selected_modes(tmp_path: Path) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    modes = ("absorption", "imaginary", "emission")
    output_dir = tmp_path / "run"
    system, ttn_config = methylene_blue_config()
    calls: list[tuple[str, str, float, bool]] = []
    run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH,
        bath_path=coeff_path,
        temp_K=0.0,
        evolve_times_by_mode={mode: [0.0, 0.5, 1.0, 1.5] for mode in modes},
        ckpt_times_by_mode={mode: [0.5, 1.0, 1.5] for mode in modes},
        ckpt_overwrite_by_mode={"absorption": False, "imaginary": True, "emission": True},
        output_dir=output_dir,
        backend="numpy",
        on_ckpt=lambda mode, path, time: calls.append((mode, path.name, time, path.exists())),
    )
    assert calls == [(mode, f"{mode}_t{time:g}.h5", time, True) for mode in modes for time in (0.5, 1.0, 1.5)]
    ckpt_names = {mode: sorted(path.name for path in (output_dir / mode).glob(f"{mode}_t*.h5")) for mode in modes}
    assert ckpt_names == {
        "absorption": ["absorption_t0.5.h5", "absorption_t1.5.h5", "absorption_t1.h5"],
        "imaginary": ["imaginary_t1.5.h5"],
        "emission": ["emission_t1.5.h5"],
    }


@pytest.mark.parametrize(("time", "suffix"), [(5000.0, "5000"), (0.5, "0.5"), (1e-5, "0.00001"), (1000000.0, "1000000"), (1000001.0, "1000001"), (0.1, "0.1")])
def test_save_aie_ckpt_names_round_trip_the_time(tmp_path: Path, time: float, suffix: str) -> None:
    h5_path = tmp_path / "absorption.h5"
    h5_path.write_bytes(b"data")
    ckpt_path = save_aie_ckpt(h5_path, time)
    assert ckpt_path.name == f"absorption_t{suffix}.h5"
    assert float(ckpt_path.stem.removeprefix("absorption_t")) == time
    assert ckpt_path.read_bytes() == b"data"


def test_run_lvc_aie_write_times_replace_old_file_with_complete_snapshots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    plot_snapshots: list[tuple[int, bool]] = []

    def record_plot(h5_path, system, **kwargs):
        with h5py.File(h5_path, "r") as h5_file:
            assert "stale_measurement" not in h5_file["evolution/data"]
            plot_snapshots.append((len(h5_file["evolution/data"]["times"]), "tno" in h5_file["evolution"]))
        return {}

    monkeypatch.setattr("molecular_systems.lvc.workflow.plot_aie_run", record_plot)
    output_dir = tmp_path / "workflow"
    h5_path = output_dir / "absorption" / "absorption.h5"
    h5_path.parent.mkdir(parents=True)
    with h5py.File(h5_path, "w") as h5_file:
        data = h5_file.create_group("evolution/data")
        data.create_dataset("times", data=np.arange(5.0))
        data.create_dataset("stale_measurement", data=np.zeros(5))
    system, ttn_config = methylene_blue_config()
    run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH,
        bath_path=coeff_path,
        temp_K=0.0,
        evolve_times_by_mode=real_time(final_time=3.0),
        schmidt_times_by_mode={"absorption": [1.0, 2.0, 3.0]},
        write_times_by_mode={"absorption": [1.0, 2.0]},
        output_dir=output_dir,
    )

    assert plot_snapshots == [(2, True), (3, True), (4, True)]
    with h5py.File(h5_path, "r") as h5_file:
        np.testing.assert_allclose(h5_file["evolution/data"]["times"][()], [0.0, 1.0, 2.0, 3.0])
        assert h5_file["evolution/data/times"].size == 4
    assert not list(h5_path.parent.glob("absorption_t*.h5"))
    assert (output_dir / "absorption" / "info.txt").exists()
    assert (output_dir / "info.txt").exists()


def test_failed_write_keeps_previous_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from molecular_systems.lvc import results

    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    save_evolution_run = results.save_evolution_run
    calls = []

    def fail_second_write(*args, **kwargs):
        calls.append(None)
        save_evolution_run(*args, **kwargs)
        if len(calls) == 2:
            raise OSError("disk full")

    monkeypatch.setattr(results, "save_evolution_run", fail_second_write)
    output_dir = tmp_path / "run"
    with pytest.raises(OSError, match="disk full"):
        system, ttn_config = methylene_blue_config()
        run_lvc_aie(
            system, ttn_config=ttn_config, **NO_GROWTH, bath_path=coeff_path, temp_K=0.0, evolve_times_by_mode=real_time(final_time=2.0),
            write_times_by_mode={"absorption": [1.0]}, output_dir=output_dir,
        )

    h5_path = output_dir / "absorption" / "absorption.h5"
    with h5py.File(h5_path, "r") as h5_file:
        assert float(h5_file["evolution/data/times"][-1]) == 1.0
    assert not list(h5_path.parent.glob(".*.tmp"))


@pytest.mark.parametrize("mode_subdir", [False, True])
def test_resume_rejects_directory_even_with_saved_file(tmp_path: Path, mode_subdir: bool) -> None:
    from molecular_systems.lvc import load_aie_resume_data

    directory = tmp_path / "absorption" if mode_subdir else tmp_path
    directory.mkdir(exist_ok=True)
    (directory / "absorption.h5").touch()
    with pytest.raises(ValueError, match="Resume path must be an HDF5 file, not a directory"):
        load_aie_resume_data(tmp_path)


def test_resume_from_saved_file_after_crash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    system, ttn_config = methylene_blue_config()
    options = dict(bath_path=coeff_path, temp_K=0.0, evolve_times_by_mode=real_time(final_time=3.0), backend="numpy", **NO_GROWTH)
    expected = run_lvc_aie(system, ttn_config=ttn_config, **options)["absorption"].evolution
    options.update(write_times_by_mode={"absorption": [1.0, 2.0]}, output_dir=tmp_path / "run")

    def crash_after_second_write(h5_path, system, **kwargs):
        with h5py.File(h5_path, "r") as h5_file:
            if float(h5_file["evolution/data/times"][-1]) == 2.0:
                raise KeyboardInterrupt
        return {}

    monkeypatch.setattr("molecular_systems.lvc.workflow.plot_aie_run", crash_after_second_write)
    with pytest.raises(KeyboardInterrupt):
        run_lvc_aie(system, ttn_config=ttn_config, **options)

    monkeypatch.setattr("molecular_systems.lvc.workflow.plot_aie_run", lambda *args, **kwargs: {})
    actual = run_lvc_aie(system, ttn_config=ttn_config, **options, resume_from=(tmp_path / "run" / "absorption" / "absorption.h5", "absorption"))["absorption"].evolution
    np.testing.assert_allclose(actual.times, [0.0, 1.0, 2.0, 3.0])
    for label, vals in expected.measurements_by_label.items():
        np.testing.assert_allclose(actual.measurements_by_label[label], vals, atol=1e-12)


def test_run_lvc_aie_resume_from_snapshot_preserves_unified_hist(tmp_path: Path) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    system, ttn_config = methylene_blue_config()

    run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH,
        bath_path=coeff_path,
        temp_K=0.0,
        evolve_times_by_mode=real_time(final_time=3.0),
        schmidt_times_by_mode={"absorption": [1.0, 2.0, 3.0]},
        ckpt_times_by_mode={"absorption": [3.0]},
        output_dir=tmp_path / "first",
    )
    snapshot_path = tmp_path / "first" / "absorption" / "absorption_t3.h5"
    with h5py.File(snapshot_path, "r") as h5_file:
        first_times = h5_file["evolution/data"]["times"][()]
        first_dcf = h5_file["evolution/data"]["dcf"][()]

    resumed_workflow = run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH,
        bath_path=coeff_path,
        temp_K=0.0,
        evolve_times_by_mode=real_time(final_time=5.0),
        schmidt_times_by_mode={"absorption": [1.0, 2.0, 3.0, 4.0, 5.0]},
        resume_from=(snapshot_path, "absorption"),
        ckpt_times_by_mode={"absorption": [4.0, 5.0]},
        output_dir=tmp_path / "resumed",
    )
    resumed_result = resumed_workflow["absorption"]
    assert resumed_result.resume_from == snapshot_path.resolve()
    np.testing.assert_allclose(resumed_result.evolution.times, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])

    for name in ("absorption.h5", "absorption_t5.h5"):
        with h5py.File(tmp_path / "resumed" / "absorption" / name, "r") as h5_file:
            data = h5_file["evolution/data"]
            np.testing.assert_allclose(data["times"][()], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
            np.testing.assert_allclose(data["times"][()][: first_times.size], first_times)
            np.testing.assert_allclose(data["dcf"][()][: first_dcf.size], first_dcf)
            np.testing.assert_allclose(data["schmidt_times"][()], [1.0, 2.0, 3.0, 4.0, 5.0])
            assert h5_file["evolution/data/times"].size == 6
    with h5py.File(tmp_path / "resumed" / "absorption" / "absorption_t4.h5", "r") as h5_file:
        np.testing.assert_allclose(h5_file["evolution/data"]["times"][()], [0.0, 1.0, 2.0, 3.0, 4.0])


def test_run_lvc_aie_rejects_ckpt_times_without_output_dir(tmp_path: Path) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    system, ttn_config = methylene_blue_config()

    with pytest.raises(ValueError, match="output_dir"):
        run_lvc_aie(system, ttn_config=ttn_config, **NO_GROWTH, bath_path=coeff_path, temp_K=0.0, evolve_times_by_mode=real_time(), ckpt_times_by_mode={"absorption": [1.0]})


def test_run_lvc_aie_rejects_write_times_without_output_dir(tmp_path: Path) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)

    with pytest.raises(ValueError, match="output_dir"):
        system, ttn_config = methylene_blue_config()
        run_lvc_aie(
            system, ttn_config=ttn_config, **NO_GROWTH,
            bath_path=coeff_path,
            temp_K=0.0,
            evolve_times_by_mode=real_time(),
            write_times_by_mode={"absorption": [1.0]},
        )


def test_run_lvc_aie_resume_from_starts_later_mode_from_saved_state(tmp_path: Path) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    system, ttn_config = methylene_blue_config()
    options = dict(ttn_config=ttn_config, **NO_GROWTH, bath_path=coeff_path, temp_K=0.0)
    imaginary = {"imaginary": [0.0, 0.5, 1.0]}

    expected = run_lvc_aie(system, **options, evolve_times_by_mode=real_time() | imaginary)
    saved_paths = save_aie_outputs(expected, tmp_path / "workflow")
    workflow = run_lvc_aie(system, **options, evolve_times_by_mode=real_time(final_time=3.0) | imaginary, resume_from=(saved_paths["absorption_h5"], "imaginary"))

    assert set(workflow) == {"imaginary"}
    result = workflow["imaginary"]
    assert (result.source_mode, result.resume_from) == ("absorption", saved_paths["absorption_h5"].resolve())
    np.testing.assert_allclose(result.evolution.times, [0.0, 0.5, 1.0])
    for label in system.population_labels:
        np.testing.assert_allclose(result.evolution.measurements_by_label[label], expected["imaginary"].evolution.measurements_by_label[label])

    for evolve_times_by_mode, resume_from, message in (
        (imaginary, (saved_paths["absorption_h5"], "absorption"), "must contain 'absorption' times"),
        (real_time() | imaginary, (saved_paths["imaginary_h5"], "absorption"), "Cannot start absorption from a saved imaginary run"),
        (imaginary, (saved_paths["absorption_h5"], "relaxation"), "resume_from mode must be one of"),
        (imaginary, saved_paths["absorption_h5"], r"\(path, mode\) pair"),
    ):
        with pytest.raises(ValueError, match=message):
            run_lvc_aie(system, **options, evolve_times_by_mode=evolve_times_by_mode, resume_from=resume_from)


def test_plot_aie_run_is_explicit_postprocess(tmp_path: Path) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path, chain_len=2)
    system, ttn_config = methylene_blue_config(chain_len=2)
    workflow = run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH, bath_path=coeff_path, temp_K=0.0, evolve_times_by_mode=real_time(), schmidt_times_by_mode={"absorption": [1.0]}
    )
    output_paths = save_aie_outputs(workflow, tmp_path / "workflow")

    plot_paths = plot_aie_run(output_paths["absorption_h5"], METHYLENE_BLUE, output_dir=tmp_path / "plots")

    assert plot_paths["fock_occ_png"] == tmp_path / "plots" / "fock_occ.png"
    assert plot_paths["fock_occ_png"].exists()
    assert "fano_png" not in plot_paths
    assert "fock_est_png" not in plot_paths
    assert plot_paths["populations_png"] == tmp_path / "plots" / "populations.png"
    assert plot_paths["coherences_png"].exists()
    assert plot_paths["fock_edge_png"] == tmp_path / "plots" / "fock_edge.png"
    assert plot_paths["fock_edge_png"].exists()
    assert plot_paths["spectrum_png"].exists()
    assert plot_paths["schmidt_png"].exists()


def test_plot_aie_run_requires_metadata_group(tmp_path: Path) -> None:
    h5_path = tmp_path / "parameters_only.h5"
    with h5py.File(h5_path, "w") as h5_file:
        data = h5_file.create_group("evolution").create_group("data")
        data["times"] = np.array([0.0, 1.0], dtype=np.float64)
        data["dcf"] = np.array([1.0, 0.5], dtype=np.complex128)
        params = h5_file.create_group("parameters")
        params["run_mode"] = "absorption"

    with pytest.raises(KeyError):
        plot_aie_run(h5_path, METHYLENE_BLUE, output_dir=tmp_path / "plots")


def test_compute_spectrum_centers_grid_on_energy_ref() -> None:
    energy_ref = 0.25
    energies, _, _ = compute_spectrum(
        np.array([0.0, 1.0], dtype=np.float64), np.array([1.0, 0.5], dtype=np.complex128), half_range=0.1, energy_ref=energy_ref
    )

    assert np.isclose(0.5 * (energies[0] + energies[-1]), energy_ref)
