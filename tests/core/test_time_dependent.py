import numpy as np
import pytest

from tests._dense_reference import hermitian_exponential
from tests._dense_tree_helpers import dense_matrix_from_tno, dense_state_from_tns
from treetn import TreeTNO, TreeTNS, TreeTopology, evolve, load_evolution_run, save_evolution_run
from treetn.backend import array_module, array_to_backend, is_cupy_array, to_numpy
from treetn.networks.sparse_tno import _sparse_form_for_site

Z = np.diag([1, -1]).astype(np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)


def test_update_rejects_shape_changes():
    topology = TreeTopology.from_bonds(sites=["root"], bonds=[], root="root")
    tns = TreeTNS.from_product_state(topology, {"root": np.array([1.0, 0.0])})
    tno = TreeTNO(topology, {"root": X[None]})

    def update(working, time):
        working.site_tensors["root"] = np.eye(3)[None]

    with pytest.raises(ValueError, match="preserve topology and tensor shapes"):
        evolve(tns, tno, evolve_times=[0, 0.1], site_ops=[], update_tdep_ham=update, backend="numpy", show_progress=False)


@pytest.mark.parametrize(
    "site,backend",
    [("root", "numpy"), ("leaf", "numpy"), pytest.param("root", "cupy", marks=pytest.mark.gpu)],
)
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
    calls = []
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
    for key in original:
        assert run.tno.site_tensors[key] is original[key]
    assert is_cupy_array(run.tno.site_tensors[site]) == (backend == "cupy")


def test_noncommuting_drive_converges_at_second_order():
    topology = TreeTopology.from_bonds(sites=["root"], bonds=[], root="root")
    initial = np.array([1.0, 0.0], dtype=complex)
    start, stop = 0.3, 0.9

    def h(time):
        return 0.3 * Z + 0.7 * time * X

    reference = _rk4_reference(h, initial, start, stop, 512)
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


def test_in_place_root_drive_refreshes_cached_fiber_form():
    topology = TreeTopology.from_bonds(sites=["root", "a", "b"], bonds=[("root", "a"), ("root", "b")], root="root")
    tns = TreeTNS.from_product_state(topology, {"root": np.array([1, 1 + 0j]) / np.sqrt(2), "a": np.array([1, 1j]) / np.sqrt(2), "b": np.array([1, 0j])})
    root = np.zeros((1, 2, 2, 2, 2), dtype=complex)
    root[0, 1, 0] = root[0, 0, 1] = np.eye(2)
    leaf_a, leaf_b = np.stack([np.eye(2), 0.3 * X]).astype(complex), np.stack([np.eye(2), 0.2 * X]).astype(complex)
    tno = TreeTNO(topology, {"root": root, "a": leaf_a, "b": leaf_b})
    assert _sparse_form_for_site(tno, "root") is not None
    times = np.array([0.0, 0.5, 1.0, 1.5])

    def update(working, time):
        working.site_tensors["root"][0, 0, 0] = time * Z

    run = evolve(tns, tno, evolve_times=times, site_ops=[], update_tdep_ham=update, backend="numpy", show_progress=False)

    exact = dense_state_from_tns(tns)
    for left, right in zip(times, times[1:]):
        h = np.kron(np.kron((left + right) / 2 * Z, np.eye(2)), np.eye(2)) + np.kron(np.eye(2), np.kron(0.3 * X, np.eye(2)) + np.kron(np.eye(2), 0.2 * X))
        exact = hermitian_exponential(h, -1j * (right - left)) @ exact
    np.testing.assert_allclose(dense_state_from_tns(run.latest_tns), exact, atol=1e-10)
