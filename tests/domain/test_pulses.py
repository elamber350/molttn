from dataclasses import replace

import h5py
import numpy as np
import pytest
from _system_helpers import FOCK_GROWTH, NO_GROWTH
from test_adaptive_fock import _molecular_problem

from molecular_systems import plot_aie_run
from molecular_systems.lvc import GaussianPulse, save_aie_outputs
from _molecules import METHYLENE_BLUE
from tests._dense_reference import hermitian_exponential
from tests._dense_tree_helpers import dense_matrix_from_tno, dense_state_from_tns
from treetn import TreeTNO, TreeTNS
from treetn.backend import is_cupy_array, to_numpy

pytestmark = pytest.mark.integration
MODELS = ("methylene_blue", "porphin")


@pytest.mark.parametrize("amplitude", [0.4, -0.4])
def test_pulse_matches_original_formula_and_envelope_fwhm(amplitude):
    pulse = GaussianPulse(amplitude=amplitude, omega=0.12, center=10, fwhm=4)
    times = np.array([0, 8, 10, 12, 30])
    offset = times - 10
    expected = amplitude * np.exp(-4 * np.log(2) * (offset / 4) ** 2) * np.cos(0.12 * offset)
    np.testing.assert_allclose(pulse(times), expected, rtol=1e-14)
    assert pulse(10) == amplitude
    assert isinstance(pulse.envelope(10), float)
    np.testing.assert_allclose(pulse.envelope(np.array([8, 12])), amplitude / 2)


@pytest.mark.parametrize("parameter, value", [("fwhm", 0), ("fwhm", -1), ("omega", -1), ("amplitude", np.nan), ("center", np.inf), ("center", 1j), ("amplitude", True)])
def test_invalid_pulse_parameters(parameter, value):
    options = dict(amplitude=0.1, omega=0.12, center=10, fwhm=4)
    options[parameter] = value
    with pytest.raises(TypeError if isinstance(value, bool) else ValueError, match=parameter):
        GaussianPulse(**options)


def _problem(model_name, tmp_path, *, fixed=False):
    runner, (system, ttn_config), path = _molecular_problem(model_name, tmp_path)
    if fixed:
        ttn_config = replace(ttn_config, fock_dim_prof_by_coord={"*": (1,)})
    return runner, (system, ttn_config), dict(bath_path=path, temp_K=0, backend="numpy", **NO_GROWTH)


@pytest.mark.parametrize("model_name", MODELS)
@pytest.mark.parametrize("grow", [False, True])
def test_checkpoint_inside_pulse_matches_uninterrupted_run_and_recovers_parameters(model_name, grow, tmp_path):
    runner, (system, ttn_config), options = _problem(model_name, tmp_path)
    options["fock_growth"] = replace(FOCK_GROWTH, thresh=1e-10) if grow else None
    pulse = GaussianPulse(amplitude=0.4, omega=0.3, center=0.05, fwhm=0.1)
    times = [0, 0.03, 0.06, 0.09]
    full = runner(
        system, ttn_config=ttn_config,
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
        for label, vals in expected.measurements_by_label.items():
            np.testing.assert_allclose(actual.measurements_by_label[label], vals, atol=2e-10)
        # Restart canonicalization can change the tensor gauge while preserving the state.
        np.testing.assert_allclose(dense_state_from_tns(actual.latest_tns), dense_state_from_tns(expected.latest_tns), atol=2e-10)
        for site, tensor in expected.tno.site_tensors.items():
            np.testing.assert_allclose(actual.tno.site_tensors[site], tensor, atol=2e-10)
    if grow:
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
        dataset = next(dataset for dataset in saved["evolution/tno/site_tensors"].values() if dataset.attrs["site"] == "system")
        tensor = dataset[()]
        tensor[0, 0, 0, 0, 0, 0] += 0.1
        dataset[...] = tensor
    with pytest.raises(ValueError, match="electronic Hamiltonian"):
        runner(system, ttn_config=ttn_config, **options, evolve_times_by_mode={"absorption": [0, 0.03, 0.06]}, resume_from=(path, "absorption"))


@pytest.mark.parametrize("model_name", MODELS)
def test_zero_amplitude_remains_in_ground_state(model_name, tmp_path):
    runner, (system, ttn_config), options = _problem(model_name, tmp_path, fixed=True)
    pulse = GaussianPulse(amplitude=0, omega=0.3, center=0.05, fwhm=0.1)
    run = runner(system, ttn_config=ttn_config, **options, pulse=pulse, evolve_times_by_mode={"absorption": [0, 0.03, 0.06]})["absorption"].evolution
    state = dense_state_from_tns(run.latest_tns)
    expected = np.zeros_like(state)
    expected[0] = 1
    np.testing.assert_allclose(state, expected, atol=1e-12)
    np.testing.assert_array_equal(run.measurements_by_label["pulse"], 0)


@pytest.mark.parametrize("amplitude", [0.4, 0.0])
def test_pulse_exports_and_plots_omit_dcfs_and_spectrum(amplitude, tmp_path):
    from plot_style import load_matplotlib

    runner, (system, ttn_config), options = _problem("methylene_blue", tmp_path, fixed=True)
    pulse = GaussianPulse(amplitude=amplitude, omega=0.3, center=0.05, fwhm=0.1)
    workflow = runner(system, ttn_config=ttn_config, **options, pulse=pulse, evolve_times_by_mode={"absorption": [0, 0.03, 0.06]})
    paths = save_aie_outputs(workflow, tmp_path / "saved")
    table = np.loadtxt(paths["absorption_driving_pulse_dat"])
    np.testing.assert_allclose(table[:, 1], pulse(table[:, 0]))
    np.testing.assert_allclose(table[:, 2], pulse.envelope(table[:, 0]))
    with h5py.File(paths["absorption_h5"]) as saved:
        assert not any(label.startswith("dcf") for label in saved["evolution/data"])
    plot_paths = plot_aie_run(paths["absorption_h5"], METHYLENE_BLUE)
    assert plot_paths["driving_pulse_png"].is_file()
    assert "spectrum_png" not in plot_paths
    assert not (paths["absorption_h5"].parent / "spectrum.png").exists()
    _, plt, _ = load_matplotlib()
    assert plt.get_fignums() == []


@pytest.mark.parametrize("dcf_labels", [("dcf", "dcf1", "dcf2"), ("dcf", "dcf_S1", "dcf_S2")])
def test_legacy_driven_dcfs_are_ignored_by_plotting_and_resume(tmp_path, dcf_labels):
    runner, (system, ttn_config), options = _problem("methylene_blue", tmp_path, fixed=True)
    pulse = GaussianPulse(amplitude=0.4, omega=0.3, center=0.05, fwhm=0.1)
    full = runner(system, ttn_config=ttn_config, **options, pulse=pulse, evolve_times_by_mode={"absorption": [0, 0.03, 0.06]})["absorption"].evolution
    workflow = runner(system, ttn_config=ttn_config, **options, pulse=pulse, evolve_times_by_mode={"absorption": [0, 0.03]})
    path = save_aie_outputs(workflow, tmp_path / "saved")["absorption_h5"]
    with h5py.File(path, "r+") as saved:
        for label in dcf_labels:
            saved["evolution/data"][label] = np.zeros(2, dtype=complex)
    assert "spectrum_png" not in plot_aie_run(path, METHYLENE_BLUE)
    assert not (path.parent / "spectrum.png").exists()
    continued = runner(system, ttn_config=ttn_config, **options, evolve_times_by_mode={"absorption": [0, 0.03, 0.06]}, resume_from=(path, "absorption"))["absorption"].evolution
    assert continued.measurements_by_label.keys() == full.measurements_by_label.keys()
    for label, expected in full.measurements_by_label.items():
        np.testing.assert_allclose(continued.measurements_by_label[label], expected, atol=2e-10)


@pytest.mark.gpu
@pytest.mark.parametrize("model_name", MODELS)
def test_cupy_pulse_matches_numpy(model_name, tmp_path):
    cupy = pytest.importorskip("cupy")
    if cupy.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("No CUDA device")
    runner, (system, ttn_config), options = _problem(model_name, tmp_path, fixed=True)
    pulse = GaussianPulse(amplitude=0.4, omega=0.3, center=0.05, fwhm=0.1)
    times = {"absorption": [0, 0.02, 0.05, 0.09]}
    cpu = runner(system, ttn_config=ttn_config, **options, pulse=pulse, evolve_times_by_mode=times)["absorption"].evolution
    options["backend"] = "cupy"
    gpu = runner(system, ttn_config=ttn_config, **options, pulse=pulse, evolve_times_by_mode=times)["absorption"].evolution
    assert all(is_cupy_array(tensor) for tensor in gpu.tno.site_tensors.values())
    state = TreeTNS(gpu.latest_tns.topology, {site: to_numpy(tensor) for site, tensor in gpu.latest_tns.site_tensors.items()})
    ham = TreeTNO(gpu.tno.topology, {site: to_numpy(tensor) for site, tensor in gpu.tno.site_tensors.items()})
    np.testing.assert_allclose(dense_state_from_tns(state), dense_state_from_tns(cpu.latest_tns), atol=2e-10)
    np.testing.assert_allclose(dense_matrix_from_tno(ham), dense_matrix_from_tno(cpu.tno), atol=2e-10)
    for label, vals in cpu.measurements_by_label.items():
        np.testing.assert_allclose(gpu.measurements_by_label[label], vals, atol=2e-10)


def _field_matrix(system, model_name, pulse, time):
    lowering = np.zeros((len(system.dipoles) + 1,) * 2, dtype=complex)
    lowering[0, 1:] = system.dipoles
    phase = np.exp(-1j * system.frame_energy * time)
    return pulse(time) * (phase * lowering + phase.conjugate() * lowering.conj().T)


@pytest.mark.parametrize("model_name", MODELS)
def test_driven_runners_match_dense_physics_and_preserve_phase_results(model_name, tmp_path):
    runner, (system, ttn_config), options = _problem(model_name, tmp_path, fixed=True)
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
        exact = hermitian_exponential(h0 + _field_matrix(system, model_name, pulse, (left + right) / 2), -1j * (right - left)) @ exact
        energies.append(np.vdot(exact, (h0 + _field_matrix(system, model_name, pulse, right)) @ exact))
    np.testing.assert_allclose(dense_state_from_tns(run.latest_tns), exact, atol=2e-10)
    np.testing.assert_allclose(run.measurements_by_label["energy"], energies, atol=2e-10)
    np.testing.assert_allclose(dense_matrix_from_tno(run.tno), h0 + _field_matrix(system, model_name, pulse, times[-1]), atol=1e-12)
    assert not any(label.startswith("dcf") for label in run.measurements_by_label)
    for result in (workflow["imaginary"], workflow["emission"]):
        np.testing.assert_allclose(dense_matrix_from_tno(result.evolution.tno), h0, atol=1e-12)
        assert result.extra_metadata["driving_enabled"] is False
        assert "pulse" not in result.evolution.measurements_by_label
        assert "dcf" in result.evolution.measurements_by_label
