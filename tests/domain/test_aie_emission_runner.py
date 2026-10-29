from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.integration

h5py = pytest.importorskip("h5py")

from _system_helpers import D1, D2, NO_GROWTH, C, methylene_blue_coeffs, methylene_blue_config, real_time, write_methylene_blue_coeffs

from molecular_systems import run_lvc_aie
from molecular_systems.lvc import inputs, network, save_aie_outputs
from molecular_systems.lvc import workflow as system_runner
from molecular_systems.lvc.network import SYS_SITE, build_initial_tns, resolve_network
from molecular_systems.lvc.workflow import _prepare_emission_initial_tns
from tests._dense_tree_helpers import dense_state_from_tns


def _imaginary_time(prefix: str = "imaginary", *, final_time: float = 1.0, dt: float = 0.5) -> dict[str, np.ndarray]:
    return real_time(prefix, final_time=final_time, dt=dt)


def test_run_lvc_aie_emission_is_pure_and_data_export_is_explicit(tmp_path: Path) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    system, ttn_config = methylene_blue_config()

    workflow = run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH,
        bath_path=coeff_path,
        temp_K=0.0,
        evolve_times_by_mode=real_time(final_time=1.0) | real_time("emission", final_time=1.0),
        schmidt_times_by_mode={"absorption": [1.0], "emission": [1.0]},
    )
    emission_result = workflow["emission"]
    assert emission_result is not None

    expected_measurements = {"dcf", "dcf_D1", "dcf_D2", "S0", "D1", "D2", "fock_occ_bath_D1_0", "fock_occ_bath_D2_0", "fock_occ_bath_D1_D2_0"}
    assert expected_measurements.issubset(emission_result.evolution.measurements_by_label)
    measurements = emission_result.evolution.measurements_by_label
    np.testing.assert_allclose(measurements["S0"][0], 1.0, atol=1e-12)
    np.testing.assert_allclose(measurements["D1"][0] + measurements["D2"][0], 1.0, atol=1e-12)
    np.testing.assert_allclose(measurements["norm"], np.sqrt(2.0), atol=1e-12)
    assert "imaginary" not in workflow

    output_paths = save_aie_outputs(workflow, tmp_path / "workflow")
    assert output_paths["absorption_h5"] == tmp_path / "workflow" / "absorption" / "absorption.h5"
    assert output_paths["emission_h5"] == tmp_path / "workflow" / "emission" / "emission.h5"
    assert "imaginary_h5" not in output_paths

    with h5py.File(output_paths["emission_h5"], "r") as h5_file:
        assert "evolution" in h5_file
        assert "metadata" in h5_file
        assert h5_file["metadata"]["run_mode"].asstr()[()] == "emission"
        assert h5_file["metadata"]["source_mode"].asstr()[()] == "absorption"
        assert h5_file["evolution/data"]["energy"].shape == h5_file["evolution/data"]["times"].shape
        np.testing.assert_allclose(h5_file["evolution/data"]["schmidt_times"][()], [1.0])
        assert set(h5_file["evolution/data"]["schmidt_coeffs"].keys()) == {f"{D1}_0", f"{D2}_0", f"{C}_0"}


def test_run_lvc_aie_with_imag_init_exports_imaginary_time_data_explicitly(tmp_path: Path) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    system, ttn_config = methylene_blue_config()

    workflow = run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH,
        bath_path=coeff_path,
        temp_K=0.0,
        evolve_times_by_mode=(
            real_time(final_time=1.0) | real_time("emission", final_time=1.0) | _imaginary_time(dt=0.5, final_time=1.0)
        ),
        schmidt_times_by_mode={"absorption": [1.0], "imaginary": [0.5, 1.0], "emission": [1.0]},
    )
    imaginary_result = workflow["imaginary"]
    emission_result = workflow["emission"]
    assert imaginary_result is not None
    assert emission_result is not None

    np.testing.assert_allclose(emission_result.evolution.measurements_by_label["norm"], np.sqrt(2.0), atol=1e-12)
    assert imaginary_result.evolution.schmidt_hist is not None

    output_paths = save_aie_outputs(workflow, tmp_path / "workflow")
    assert output_paths["imaginary_h5"] == tmp_path / "workflow" / "imaginary" / "imaginary.h5"
    assert output_paths["emission_h5"] == tmp_path / "workflow" / "emission" / "emission.h5"

    with h5py.File(output_paths["emission_h5"], "r") as h5_file:
        metadata = h5_file["metadata"]
        assert metadata["source_mode"].asstr()[()] == "imaginary"

    with h5py.File(output_paths["imaginary_h5"], "r") as h5_file:
        data = h5_file["evolution/data"]
        metadata = h5_file["metadata"]
        np.testing.assert_allclose(data["times"][()], [0.0, 0.5, 1.0], atol=1e-12, rtol=0.0)
        assert data["dcf"].shape == (3,)
        assert data["D1"].shape == (3,)
        assert data["energy"].shape == data["times"].shape
        assert metadata["run_mode"].asstr()[()] == "imaginary"
        assert metadata["source_mode"].asstr()[()] == "absorption"
        np.testing.assert_allclose(data["schmidt_times"][()], [0.5, 1.0])
        assert set(data["schmidt_coeffs"].keys()) == {f"{D1}_0", f"{D2}_0", f"{C}_0"}
        for site in data["schmidt_coeffs"].keys():
            coeffs = data["schmidt_coeffs"][site][()]
            np.testing.assert_allclose(np.sum(coeffs * coeffs, axis=1), 1.0, atol=1e-12, rtol=0.0)


def test_run_lvc_aie_imaginary_workflow_uses_supplied_times(tmp_path: Path) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    system, ttn_config = methylene_blue_config()

    workflow = run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH,
        bath_path=coeff_path,
        temp_K=0.0,
        evolve_times_by_mode=real_time(final_time=1.0) | real_time("emission", final_time=1.0) | {"imaginary": [0.0, 0.6, 1.0]},
        schmidt_times_by_mode={"imaginary": [0.6, 1.0]},
    )

    imaginary_result = workflow["imaginary"]
    assert imaginary_result is not None
    np.testing.assert_allclose(imaginary_result.evolution.times, [0.0, 0.6, 1.0], atol=1e-12, rtol=0.0)
    assert "energy" in imaginary_result.evolution.measurements_by_label
    assert imaginary_result.evolution.measurements_by_label["energy"].shape == imaginary_result.evolution.times.shape
    assert imaginary_result.evolution.schmidt_hist is not None
    assert not hasattr(imaginary_result.evolution, "schmidt_normalization")
    schmidt_times, schmidt_coeffs = imaginary_result.evolution.schmidt_hist
    np.testing.assert_allclose(schmidt_times, [0.6, 1.0], atol=1e-12, rtol=0.0)
    assert set(schmidt_coeffs) == {f"{D1}_0", f"{D2}_0", f"{C}_0"}
    for coeffs in schmidt_coeffs.values():
        np.testing.assert_allclose(np.sum(coeffs * coeffs, axis=1), 1.0, atol=1e-12, rtol=0.0)


def test_run_lvc_aie_allows_imaginary_without_emission(tmp_path: Path) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    system, ttn_config = methylene_blue_config()

    workflow = run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH,
        bath_path=coeff_path,
        temp_K=0.0,
        evolve_times_by_mode=real_time(final_time=1.0) | _imaginary_time(dt=0.5, final_time=1.0),
    )

    assert "imaginary" in workflow
    assert "emission" not in workflow
    assert workflow["imaginary"].source_mode == "absorption"
    np.testing.assert_allclose(workflow["imaginary"].evolution.times, [0.0, 0.5, 1.0], atol=1e-12, rtol=0.0)

    output_paths = save_aie_outputs(workflow, tmp_path / "workflow")
    assert "imaginary_h5" in output_paths
    assert "emission_h5" not in output_paths


def test_run_lvc_aie_resumes_imaginary_mode_without_absorption_output(tmp_path: Path) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    system, ttn_config = methylene_blue_config()

    first_workflow = run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH,
        bath_path=coeff_path,
        temp_K=0.0,
        evolve_times_by_mode=real_time(final_time=1.0) | _imaginary_time(dt=0.5, final_time=1.0),
        schmidt_times_by_mode={"imaginary": [0.5, 1.0]},
    )
    first_paths = save_aie_outputs(first_workflow, tmp_path / "first")

    resumed_workflow = run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH,
        bath_path=coeff_path,
        temp_K=0.0,
        evolve_times_by_mode=real_time(final_time=1.0) | _imaginary_time(dt=0.5, final_time=2.0),
        schmidt_times_by_mode={"imaginary": [0.5, 1.0, 1.5, 2.0]},
        resume_path=first_paths["imaginary_h5"],
        resume_mode="imaginary",
    )

    assert "absorption" not in resumed_workflow
    assert "emission" not in resumed_workflow
    assert "imaginary" in resumed_workflow
    assert resumed_workflow["imaginary"].resume_path == first_paths["imaginary_h5"].resolve()
    assert resumed_workflow["imaginary"].source_mode == "absorption"
    np.testing.assert_allclose(resumed_workflow["imaginary"].evolution.times, [0.0, 0.5, 1.0, 1.5, 2.0])

    resumed_paths = save_aie_outputs(resumed_workflow, tmp_path / "resumed")
    assert "absorption_h5" not in resumed_paths
    assert "imaginary_h5" in resumed_paths
    with h5py.File(resumed_paths["imaginary_h5"], "r") as h5_file:
        np.testing.assert_allclose(h5_file["evolution/data"]["times"][()], [0.0, 0.5, 1.0, 1.5, 2.0])
        np.testing.assert_allclose(h5_file["evolution/data"]["schmidt_times"][()], [0.5, 1.0, 1.5, 2.0])
        assert h5_file["metadata"]["resume_path"].asstr()[()] == str(first_paths["imaginary_h5"].resolve())


def test_run_lvc_aie_resumes_emission_mode_without_replaying_prior_modes(tmp_path: Path) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    system, ttn_config = methylene_blue_config()

    first_workflow = run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH,
        bath_path=coeff_path,
        temp_K=0.0,
        evolve_times_by_mode=real_time(final_time=1.0) | real_time("emission", final_time=1.0),
        schmidt_times_by_mode={"emission": [1.0]},
    )
    first_paths = save_aie_outputs(first_workflow, tmp_path / "first")

    resumed_workflow = run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH,
        bath_path=coeff_path,
        temp_K=0.0,
        evolve_times_by_mode=(
            real_time(final_time=1.0) | _imaginary_time(final_time=1.0) | real_time("emission", final_time=2.0)
        ),
        schmidt_times_by_mode={"emission": [1.0, 2.0]},
        resume_path=first_paths["emission_h5"],
        resume_mode="emission",
    )

    assert "absorption" not in resumed_workflow
    assert "imaginary" not in resumed_workflow
    assert "emission" in resumed_workflow
    assert resumed_workflow["emission"].resume_path == first_paths["emission_h5"].resolve()
    assert resumed_workflow["emission"].source_mode == "absorption"
    np.testing.assert_allclose(resumed_workflow["emission"].evolution.times, [0.0, 1.0, 2.0])

    resumed_paths = save_aie_outputs(resumed_workflow, tmp_path / "resumed")
    assert "absorption_h5" not in resumed_paths
    assert "imaginary_h5" not in resumed_paths
    assert "emission_h5" in resumed_paths
    with h5py.File(resumed_paths["emission_h5"], "r") as h5_file:
        np.testing.assert_allclose(h5_file["evolution/data"]["times"][()], [0.0, 1.0, 2.0])
        assert h5_file["metadata"]["run_mode"].asstr()[()] == "emission"
        assert h5_file["metadata"]["source_mode"].asstr()[()] == "absorption"


def test_imaginary_propagation_does_not_apply_emission_initial_tns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    system, ttn_config = methylene_blue_config()
    initial_tns_calls = 0
    real_prepare_initial_tns = system_runner._prepare_emission_initial_tns

    def counting_prepare_initial_tns(config_arg, source):
        nonlocal initial_tns_calls
        initial_tns_calls += 1
        return real_prepare_initial_tns(config_arg, source)

    monkeypatch.setattr(system_runner, "_prepare_emission_initial_tns", counting_prepare_initial_tns)

    run_lvc_aie(
        system, ttn_config=ttn_config, **NO_GROWTH,
        bath_path=coeff_path,
        temp_K=0.0,
        evolve_times_by_mode=(
            real_time(final_time=1.0) | real_time("emission", final_time=1.0) | _imaginary_time(final_time=1.0)
        ),
    )

    assert initial_tns_calls == 1


def test_run_lvc_aie_reuses_shared_setup_for_imaginary_workflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    system, ttn_config = methylene_blue_config()
    absorption = real_time(final_time=1.0)
    imaginary = _imaginary_time(final_time=1.0)
    emission = real_time("emission", dt=0.5, final_time=1.0)
    calls = {"requested_chi_by_bond": 0, "bath": 0, "operators": 0}

    real_requested_chi = network.build_requested_chi
    real_coeffs = inputs.load_bath
    real_operators = network.build_site_ops

    def count_requested_chi(*args, **kwargs):
        calls["requested_chi_by_bond"] += 1
        return real_requested_chi(*args, **kwargs)

    def count_coeffs(*args, **kwargs):
        calls["bath"] += 1
        return real_coeffs(*args, **kwargs)

    def count_operators(*args, **kwargs):
        calls["operators"] += 1
        return real_operators(*args, **kwargs)

    monkeypatch.setattr(network, "build_requested_chi", count_requested_chi)
    monkeypatch.setattr(inputs, "load_bath", count_coeffs)
    monkeypatch.setattr(network, "build_site_ops", count_operators)

    workflow = run_lvc_aie(system, ttn_config=ttn_config, **NO_GROWTH, bath_path=coeff_path, temp_K=0.0, evolve_times_by_mode=absorption | imaginary | emission)

    assert calls == {"requested_chi_by_bond": 1, "bath": 1, "operators": 1}
    assert workflow["absorption"].config["energies"] == system.energies
    assert workflow["absorption"].config["fock_dim_prof"] == ttn_config.fock_dim_prof
    np.testing.assert_allclose(workflow["absorption"].evolution.times, absorption["absorption"])
    assert "imaginary" in workflow
    assert workflow["imaginary"].config is workflow["absorption"].config
    np.testing.assert_allclose(workflow["imaginary"].evolution.times, imaginary["imaginary"])
    assert "emission" in workflow
    assert workflow["emission"].config is workflow["absorption"].config
    np.testing.assert_allclose(workflow["emission"].evolution.times, emission["emission"])


@pytest.mark.parametrize("entangled", [False, True])
def test_prepare_emission_initial_tns_normalizes_each_branch_in_place(entangled) -> None:
    system, ttn_config = methylene_blue_config(dipoles=(1.5, -0.5))
    source = build_initial_tns(resolve_network(system, methylene_blue_coeffs(), ttn_config=ttn_config))
    source.site_tensors[SYS_SITE][0, 0, 0, 0, :] = np.array([1.0, 2.0, 3.0], dtype=np.complex128)
    if entangled:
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
    assert np.linalg.norm(actual[0]) == pytest.approx(1.0)
    assert np.linalg.norm(actual[1:]) == pytest.approx(1.0)
    assert np.linalg.norm(actual) == pytest.approx(np.sqrt(2.0))


def test_doorway_preparation_rejects_zero_norm_branches() -> None:
    with pytest.raises(ValueError, match="zero"):
        system, ttn_config = methylene_blue_config(dipoles=(0.0, 0.0))
        build_initial_tns(resolve_network(system, methylene_blue_coeffs(), ttn_config=ttn_config))
    system, ttn_config = methylene_blue_config(dipoles=(1.5, -0.5))
    source = build_initial_tns(resolve_network(system, methylene_blue_coeffs(), ttn_config=ttn_config))
    source.site_tensors[SYS_SITE][0, 0, 0, 0, :] = [1.0, 1.0, 3.0]
    with pytest.raises(ValueError, match="zero"):
        _prepare_emission_initial_tns(system, source)


def test_real_time_propagation_uses_nonuniform_grid(tmp_path: Path) -> None:
    coeff_path = tmp_path / "bath.hdf5"
    write_methylene_blue_coeffs(coeff_path)
    system, ttn_config = methylene_blue_config()

    workflow = run_lvc_aie(system, ttn_config=ttn_config, **NO_GROWTH, bath_path=coeff_path, temp_K=0.0, evolve_times_by_mode={"absorption": [0.0, 0.6, 1.0]})

    np.testing.assert_allclose(workflow["absorption"].evolution.times, [0.0, 0.6, 1.0], atol=1e-12, rtol=0.0)


def test_run_lvc_aie_rejects_invalid_mode_argument_combinations(tmp_path: Path) -> None:
    system, ttn_config = methylene_blue_config()
    missing_coeffs = tmp_path / "missing.hdf5"

    with pytest.raises(TypeError, match="run_mode"):
        run_lvc_aie(system, ttn_config=ttn_config, **NO_GROWTH, bath_path=missing_coeffs, temp_K=0.0, evolve_times_by_mode=real_time(), run_mode="emission")

    with pytest.raises(TypeError, match="emission_init"):
        run_lvc_aie(
            system, ttn_config=ttn_config, **NO_GROWTH,
            bath_path=missing_coeffs,
            temp_K=0.0,
            evolve_times_by_mode=real_time() | real_time("emission"),
            emission_init="thermal",
        )
