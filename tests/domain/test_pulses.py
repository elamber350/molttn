from dataclasses import replace

import h5py
import numpy as np
import pytest
from _molecules import METHYLENE_BLUE
from _system_helpers import FOCK_GROWTH, NO_GROWTH, molecular_problem, physical_measurements

from molecular_systems import plot_aie_run
from molecular_systems.lvc import GaussianPulse, save_aie_outputs
from tests._dense_reference import hermitian_exponential
from tests._dense_tree_helpers import dense_matrix_from_tno, dense_state_from_tns
from treetn import TreeTNO, TreeTNS
from treetn.backend import is_cupy_array, to_numpy
from treetn.networks import BandedTensor, tno_tensor_to_backend

pytestmark = pytest.mark.integration


def _dense(tensor):
    return to_numpy(tensor.todense() if isinstance(tensor, BandedTensor) else tensor)


def _problem(model_name, tmp_path, *, fixed=False):
    runner, (system, ttn_config), path = molecular_problem(model_name, tmp_path)
    if fixed:
        ttn_config = replace(ttn_config, fock_dim_prof_by_coord={"*": (1,)})
    return runner, (system, ttn_config), dict(bath_path=path, temp_K=0, backend="numpy", **NO_GROWTH)


def _field_matrix(system, pulse, time):
    lowering = np.zeros((len(system.dipoles) + 1,) * 2, dtype=complex)
    lowering[0, 1:] = system.dipoles
    phase = np.exp(-1j * system.frame_energy * time)
    return pulse(time) * (phase * lowering + phase.conjugate() * lowering.conj().T)


def test_pulse_formula_envelope_and_validation():
    times = np.array([0, 8, 10, 12, 30])
    offset = times - 10
    for amp in (0.4, -0.4):
        pulse = GaussianPulse(amplitude=amp, omega=0.12, center=10, fwhm=4)
        expected = amp * np.exp(-4 * np.log(2) * (offset / 4) ** 2) * np.cos(0.12 * offset)
        np.testing.assert_allclose(pulse(times), expected, rtol=1e-14)
        assert pulse(10) == amp and isinstance(pulse.envelope(10), float)
        np.testing.assert_allclose(pulse.envelope(np.array([8, 12])), amp / 2)

    for bad in ({"fwhm": 0}, {"omega": -1}, {"amplitude": np.nan}, {"center": 1j}):
        with pytest.raises(ValueError):
            GaussianPulse(**(dict(amplitude=0.1, omega=0.12, center=10, fwhm=4) | bad))


def test_driven_runner_matches_dense_physics_and_preserves_phase_results(tmp_path):
    runner, (system, ttn_config), options = _problem("porphin", tmp_path, fixed=True)
    pulse = GaussianPulse(amplitude=0.4, omega=0.3, center=0.05, fwhm=0.1)
    times = np.array([0.0, 0.02, 0.05, 0.09])
    static = runner(system, ttn_config=ttn_config, **options, evolve_times_by_mode={"absorption": [0]})["absorption"].evolution.tno
    h0 = dense_matrix_from_tno(static)
    workflow = runner(system, ttn_config=ttn_config, **options, pulse=pulse, evolve_times_by_mode={"absorption": times, "imaginary": [0, 0.01], "emission": [0, 0.01]})
    run = workflow["absorption"].evolution

    exact = np.zeros(h0.shape[0], dtype=complex)
    exact[0] = 1
    energies = [0.0]
    for left, right in zip(times, times[1:]):
        exact = hermitian_exponential(h0 + _field_matrix(system, pulse, (left + right) / 2), -1j * (right - left)) @ exact
        energies.append(np.vdot(exact, (h0 + _field_matrix(system, pulse, right)) @ exact))
    np.testing.assert_allclose(dense_state_from_tns(run.latest_tns), exact, atol=2e-10)
    np.testing.assert_allclose(run.measurements_by_label["energy"], energies, atol=2e-10)
    np.testing.assert_allclose(dense_matrix_from_tno(run.tno), h0 + _field_matrix(system, pulse, times[-1]), atol=1e-12)
    assert not any(label.startswith("dcf") for label in run.measurements_by_label)
    for result in (workflow["imaginary"], workflow["emission"]):
        np.testing.assert_allclose(dense_matrix_from_tno(result.evolution.tno), h0, atol=1e-12)
        assert result.extra_metadata["driving_enabled"] is False and "pulse" not in result.evolution.measurements_by_label and "dcf" in result.evolution.measurements_by_label


def test_zero_amplitude_ground_state_and_driven_export_omits_dcfs(tmp_path):
    runner, (system, ttn_config), options = _problem("methylene_blue", tmp_path, fixed=True)
    zero_pulse = GaussianPulse(amplitude=0, omega=0.3, center=0.05, fwhm=0.1)
    workflow = runner(system, ttn_config=ttn_config, **options, pulse=zero_pulse, evolve_times_by_mode={"absorption": [0, 0.03, 0.06]})
    state = dense_state_from_tns(workflow["absorption"].evolution.latest_tns)
    expected = np.zeros_like(state)
    expected[0] = 1
    np.testing.assert_allclose(state, expected, atol=1e-12)
    np.testing.assert_array_equal(workflow["absorption"].evolution.measurements_by_label["pulse"], 0)

    paths = save_aie_outputs(workflow, tmp_path / "saved")
    table = np.loadtxt(paths["absorption_driving_pulse_dat"])
    np.testing.assert_allclose(table[:, 1], zero_pulse(table[:, 0]))
    with h5py.File(paths["absorption_h5"]) as saved:
        assert not any(label.startswith("dcf") for label in saved["evolution/data"])
    plot_paths = plot_aie_run(paths["absorption_h5"], METHYLENE_BLUE)
    assert plot_paths["driving_pulse_png"].is_file() and "spectrum_png" not in plot_paths


def test_checkpoint_inside_pulse_with_fock_growth_matches_uninterrupted_run(tmp_path):
    runner, (system, ttn_config), options = _problem("methylene_blue", tmp_path)
    options["fock_growth"] = replace(FOCK_GROWTH, thresh=1e-10)
    pulse = GaussianPulse(amplitude=0.4, omega=0.3, center=0.05, fwhm=0.1)
    times = [0, 0.03, 0.06, 0.09]
    full = runner(
        system,
        ttn_config=ttn_config,
        **options,
        pulse=pulse,
        evolve_times_by_mode={mode: times for mode in ("absorption", "imaginary", "emission")},
        ckpt_times_by_mode={mode: [0.06] for mode in ("absorption", "imaginary", "emission")},
        output_dir=tmp_path / "checkpoints",
    )
    for mode in ("absorption", "imaginary", "emission"):
        checkpoint = tmp_path / "checkpoints" / mode / f"{mode}_t0.06.h5"
        with h5py.File(checkpoint) as saved:
            assert saved["metadata/pulse_center"][()] == pulse.center
        continued = runner(system, ttn_config=ttn_config, **options, evolve_times_by_mode={mode: times}, resume_from=(checkpoint, mode))
        expected, actual = full[mode].evolution, continued[mode].evolution
        assert actual.latest_tns.phys_dim_by_site == expected.latest_tns.phys_dim_by_site
        for label, vals in physical_measurements(expected).items():
            np.testing.assert_allclose(actual.measurements_by_label[label], vals, atol=2e-10)
        np.testing.assert_allclose(dense_state_from_tns(actual.latest_tns), dense_state_from_tns(expected.latest_tns), atol=2e-10)
        for site, tensor in expected.tno.site_tensors.items():
            np.testing.assert_allclose(_dense(actual.tno.site_tensors[site]), _dense(tensor), atol=2e-10)
    assert any(vals[-1] > vals[0] for label, vals in full["absorption"].evolution.measurements_by_label.items() if label.startswith("phys_dim_"))


def test_resume_rejects_changed_pulse_and_elec_ham(tmp_path):
    runner, (system, ttn_config), options = _problem("methylene_blue", tmp_path, fixed=True)
    pulse = GaussianPulse(amplitude=0.4, omega=0.3, center=0.05, fwhm=0.1)
    result = runner(system, ttn_config=ttn_config, **options, pulse=pulse, evolve_times_by_mode={"absorption": [0, 0.03]})
    path = save_aie_outputs(result, tmp_path / "saved")["absorption_h5"]
    with pytest.raises(ValueError, match="Pulse parameters differ"):
        runner(system, ttn_config=ttn_config, **options, pulse=replace(pulse, center=0.06), evolve_times_by_mode={"absorption": [0, 0.03, 0.06]}, resume_from=(path, "absorption"))
    with pytest.raises(ValueError, match="energy reference differs"):
        runner(
            system=replace(system, energies=(system.energies[0] + 0.1, *system.energies[1:])),
            ttn_config=ttn_config,
            **options,
            evolve_times_by_mode={"absorption": [0, 0.03, 0.06]},
            resume_from=(path, "absorption"),
        )
    with h5py.File(path, "r+") as saved:
        dataset = next(ds for ds in saved["evolution/tno/site_tensors"].values() if ds.attrs["site"] == "system")
        tensor = dataset[()]
        tensor[0, 0, 0, 0, 0, 0] += 0.1
        dataset[...] = tensor
    with pytest.raises(ValueError, match="electronic Hamiltonian"):
        runner(system, ttn_config=ttn_config, **options, evolve_times_by_mode={"absorption": [0, 0.03, 0.06]}, resume_from=(path, "absorption"))


@pytest.mark.gpu
def test_cupy_pulse_matches_numpy(tmp_path):
    cupy = pytest.importorskip("cupy")
    if cupy.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("No CUDA device")
    runner, (system, ttn_config), options = _problem("methylene_blue", tmp_path, fixed=True)
    pulse = GaussianPulse(amplitude=0.4, omega=0.3, center=0.05, fwhm=0.1)
    times = {"absorption": [0, 0.02, 0.05, 0.09]}
    cpu = runner(system, ttn_config=ttn_config, **options, pulse=pulse, evolve_times_by_mode=times)["absorption"].evolution
    gpu = runner(system, ttn_config=ttn_config, **(options | {"backend": "cupy"}), pulse=pulse, evolve_times_by_mode=times)["absorption"].evolution
    assert all(is_cupy_array(t.diagonals if isinstance(t, BandedTensor) else t) for t in gpu.tno.site_tensors.values())
    state = TreeTNS(gpu.latest_tns.topology, {site: to_numpy(t) for site, t in gpu.latest_tns.site_tensors.items()})
    ham = TreeTNO(gpu.tno.topology, {site: tno_tensor_to_backend(t, "numpy") for site, t in gpu.tno.site_tensors.items()})
    np.testing.assert_allclose(dense_state_from_tns(state), dense_state_from_tns(cpu.latest_tns), atol=2e-10)
    np.testing.assert_allclose(dense_matrix_from_tno(ham), dense_matrix_from_tno(cpu.tno), atol=2e-10)
    for label, vals in physical_measurements(cpu).items():
        np.testing.assert_allclose(gpu.measurements_by_label[label], vals, atol=2e-10)
