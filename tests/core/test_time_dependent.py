from importlib import import_module

import numpy as np
import pytest

from tests._dense_reference import hermitian_exponential
from tests._dense_tree_helpers import dense_matrix_from_tno, dense_state_from_tns
from treetn import TreeTNO, TreeTNS, TreeTopology, evolve, load_evolution_run, save_evolution_run
from treetn.backend import array_module, array_to_backend, is_cupy_array, to_numpy

Z = np.diag([1, -1]).astype(np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)


def test_static_evolution_reuses_cached_environments(monkeypatch):
    module = import_module("treetn.dynamics.evolve")
    original = module._compute_awa_child_envs
    calls = []

    def compute(*args):
        calls.append(None)
        return original(*args)

    monkeypatch.setattr(module, "_compute_awa_child_envs", compute)
    topology = TreeTopology.from_bonds(sites=["root"], bonds=[], root="root")
    tns = TreeTNS.from_product_state(topology, {"root": np.array([1.0, 0.0])})
    tno = TreeTNO(topology, {"root": X[None]})
    evolve(tns, tno, evolve_times=[0, 0.1, 0.2], site_ops=[], backend="numpy", show_progress=False)
    assert len(calls) == 1


def test_update_rejects_shape_changes():
    topology = TreeTopology.from_bonds(sites=["root"], bonds=[], root="root")
    tns = TreeTNS.from_product_state(topology, {"root": np.array([1.0, 0.0])})
    tno = TreeTNO(topology, {"root": X[None]})

    def update(working, time):
        working.site_tensors["root"] = np.eye(3)[None]

    with pytest.raises(ValueError, match="preserve topology and tensor shapes"):
        evolve(tns, tno, evolve_times=[0, 0.1], site_ops=[], update_tdep_ham=update, backend="numpy", show_progress=False)


@pytest.mark.parametrize("site", ["root", "leaf"])
@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_driven_tree_matches_midpoint_dense_reference_and_endpoint_checkpoints(site, backend, tmp_path):
    if backend == "cupy":
        cupy = pytest.importorskip("cupy")
        if cupy.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device")
    topology = TreeTopology.from_bonds(sites=["root", "leaf"], bonds=[("root", "leaf")], root="root")
    states = {"root": np.array([np.sqrt(0.8), np.sqrt(0.2)]), "leaf": np.array([1, 1j]) / np.sqrt(2)}
    tns = TreeTNS.from_product_state(topology, states)
    tno = TreeTNO(topology, {"root": np.eye(2, dtype=complex)[None, None], "leaf": np.eye(2, dtype=complex)[None]})
    tno.site_tensors = {key: array_to_backend(tensor, backend) for key, tensor in tno.site_tensors.items()}
    original = tno.site_tensors.copy()
    times = np.array([0.4, 0.55, 0.9, 1.0])
    calls, energies = [], []
    exact = dense_state_from_tns(tns)
    expected_states = [exact]

    def h(time):
        local = 0.3 * Z + time * X
        return np.kron(local, np.eye(2)) if site == "root" else np.kron(np.eye(2), local)

    for left, right in zip(times, times[1:]):
        exact = hermitian_exponential(h((left + right) / 2), -1j * (right - left)) @ exact
        expected_states.append(exact)
    energies = [np.vdot(state, h(time) @ state) for state, time in zip(expected_states, times)]

    def update(working, time):
        calls.append(time)
        xp = array_module(working.site_tensors[site])
        working.site_tensors[site][...] = xp.asarray(0.3 * Z + time * X)

    def checkpoint(run):
        path = tmp_path / f"{run.times[-1]}.h5"
        save_evolution_run(run, path)
        saved = load_evolution_run(path)
        np.testing.assert_allclose(dense_matrix_from_tno(saved.tno), h(run.times[-1]), atol=1e-12)
        np.testing.assert_allclose(dense_state_from_tns(saved.latest_tns), expected_states[len(run.times) - 1], atol=2e-10)

    run = evolve(tns, tno, evolve_times=times, site_ops=[], update_tdep_ham=update, after_step_hook=checkpoint, backend=backend, show_progress=False)
    expected_calls = [times[0]]
    for left, right in zip(times, times[1:]):
        expected_calls.extend(((left + right) / 2, right))
    np.testing.assert_allclose(calls, expected_calls)
    np.testing.assert_allclose(run.measurements_by_label["energy"], energies, atol=2e-10)
    state = dense_state_from_tns(TreeTNS(topology, {key: to_numpy(tensor) for key, tensor in run.latest_tns.site_tensors.items()}))
    np.testing.assert_allclose(state, exact, atol=2e-10)
    np.testing.assert_allclose(np.vdot(state, state), 1, atol=1e-12)
    for key in original:
        assert run.tno.site_tensors[key] is original[key]
    updated = TreeTNO(topology, {key: to_numpy(tensor) for key, tensor in tno.site_tensors.items()})
    np.testing.assert_allclose(dense_matrix_from_tno(updated), h(times[-1]), atol=1e-12)
    assert is_cupy_array(run.tno.site_tensors[site]) == (backend == "cupy")


def test_noncommuting_drive_converges_at_second_order():
    topology = TreeTopology.from_bonds(sites=["root"], bonds=[], root="root")
    initial = np.array([1.0, 0.0], dtype=complex)
    start, stop = 0.3, 0.9

    def h(time):
        return 0.3 * Z + 0.7 * time * X

    reference = _rk4_reference(h, initial, start, stop, 512)
    np.testing.assert_allclose(reference, _rk4_reference(h, initial, start, stop, 256), atol=1e-12, rtol=0)
    errors = []
    for steps in (6, 12):
        tns = TreeTNS.from_product_state(topology, {"root": initial})
        tno = TreeTNO(topology, {"root": h(start)[None]})

        def update(working, time):
            working.site_tensors["root"][0] = h(time)

        run = evolve(tns, tno, evolve_times=np.linspace(start, stop, steps + 1), site_ops=[], update_tdep_ham=update, backend="numpy", show_progress=False)
        errors.append(np.linalg.norm(run.latest_tns.site_tensors["root"].ravel() - reference))
    assert 3.8 < errors[0] / errors[1] < 4.2


def _rk4_reference(hamiltonian, initial, start, stop, steps):
    """Independent fourth-order integration of the dense Schrodinger equation."""
    state = initial.copy()
    dt = (stop - start) / steps
    for step in range(steps):
        time = start + step * dt
        k1 = -1j * hamiltonian(time) @ state
        k2 = -1j * hamiltonian(time + dt / 2) @ (state + dt * k1 / 2)
        k3 = -1j * hamiltonian(time + dt / 2) @ (state + dt * k2 / 2)
        k4 = -1j * hamiltonian(time + dt) @ (state + dt * k3)
        state += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return state
