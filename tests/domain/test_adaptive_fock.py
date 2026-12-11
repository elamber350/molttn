from dataclasses import replace

import h5py
import numpy as np
import pytest
from _system_helpers import D1, NO_GROWTH, molecular_problem, physical_measurements

from chain_mapping import ChainCoeffs
from molecular_systems import FockGrowth
from molecular_systems.bath_chains.adaptive import make_fock_grow_hook
from molecular_systems.bath_chains.branch import ChainBranch
from molecular_systems.bath_chains.operators import build_fock_site_ops
from tests._dense_reference import hermitian_exponential
from treetn import evolve, load_evolution_run
from treetn.backend import is_cupy_array, to_numpy
from treetn.networks import TreeTNO, TreeTNS, validate_tns_tno_compatibility
from treetn.networks.topology import TreeTopology

pytestmark = pytest.mark.integration


def _branch(*fock_dims):
    n = len(fock_dims)
    return ChainBranch(ChainCoeffs("osc", np.zeros(n), np.zeros(n), temp_K=0.0), "sys", fock_dims=fock_dims, chi_dims=(1,) * n)


def test_fock_grow_hook_is_per_site_strict_and_state_preserving():
    topology = TreeTopology.from_bonds(sites=["a", "b"], bonds=[("a", "b")], root="a")
    factories = {"a": lambda dim: np.eye(dim)[None, None], "b": lambda dim: np.eye(dim)[None]}
    for grow_step in (1, 3):
        tns = TreeTNS.from_product_state(topology, {"a": np.array([1.0, 2.0]), "b": np.array([3.0, 4.0])})
        tno = TreeTNO(topology, {site: factory(2) for site, factory in factories.items()})
        original = tns.copy()
        grow = make_fock_grow_hook(factories, FockGrowth(thresh=0.1, offset=0, step=grow_step))
        assert grow(tns, tno, {"fock_edge_0_a": 0.1, "fock_edge_0_b": 0.2})
        assert tns.phys_dim_by_site == {"a": 2, "b": 2 + grow_step}
        np.testing.assert_array_equal(tns.site_tensors["a"], original.site_tensors["a"])
        np.testing.assert_array_equal(tns.site_tensors["b"][..., :2], original.site_tensors["b"])
        np.testing.assert_array_equal(tns.site_tensors["b"][..., 2:], 0)
        validate_tns_tno_compatibility(tns, tno)

    with pytest.raises(ValueError, match=r"fock_edge_offset=2.*dimension \(2\)"):
        build_fock_site_ops(_branch(3, 2), fock_edge_offset=2)


@pytest.mark.parametrize("model_name,offset", [("methylene_blue", 0), ("porphin", 1)])
def test_grow_across_phases_and_checkpoint_resume(model_name, offset, tmp_path):
    runner, (system, ttn_config), path = molecular_problem(model_name, tmp_path)
    if offset:
        ttn_config = replace(ttn_config, fock_dim_prof_by_coord={"*": (offset + 1,)})
    times = [0.0, 0.03, 0.06, 0.09]
    threshold, grow_step = 1e-10, 2
    options = dict(bath_path=path, temp_K=0, backend="numpy", chain_growth=None, fock_growth=FockGrowth(thresh=threshold, offset=offset, step=grow_step))
    full = runner(
        system,
        ttn_config=ttn_config,
        **options,
        evolve_times_by_mode={mode: times for mode in ("absorption", "imaginary", "emission")},
        ckpt_times_by_mode={mode: [0.06] for mode in ("absorption", "imaginary", "emission")},
        output_dir=tmp_path / "checkpoints",
    )
    for mode in ("absorption", "imaginary", "emission"):
        expected = full[mode].evolution
        checkpoint = tmp_path / "checkpoints" / mode / f"{mode}_t0.06.h5"
        load_evolution_run(checkpoint)
        with h5py.File(checkpoint, "r") as f:
            assert (f["metadata/fock_growth/thresh"][()], f["metadata/fock_growth/step"][()], f["metadata/fock_growth/offset"][()]) == (threshold, grow_step, offset)
        actual = runner(system, ttn_config=ttn_config, **options, evolve_times_by_mode={mode: times}, resume_from=(checkpoint, mode))[mode].evolution
        validate_tns_tno_compatibility(actual.latest_tns, actual.tno)
        assert actual.latest_tns.phys_dim_by_site == expected.latest_tns.phys_dim_by_site
        assert actual.latest_tns.chi_by_bond == expected.latest_tns.chi_by_bond
        for label, vals in physical_measurements(expected).items():
            np.testing.assert_allclose(actual.measurements_by_label[label], vals, atol=1e-11)
            if label.startswith("phys_dim_"):
                site = label.removeprefix("phys_dim_")
                edge = expected.measurements_by_label[f"fock_edge_{offset}_{site}"].real
                np.testing.assert_array_equal(np.diff(vals), grow_step * (edge[:-1] > threshold))
    for first, second in ((full["absorption"], full["imaginary"]), (full["imaginary"], full["emission"])):
        for label, vals in first.evolution.measurements_by_label.items():
            if label.startswith("phys_dim_"):
                assert vals[-1] == second.evolution.measurements_by_label[label][0]
    assert any(vals[-1] > vals[0] for label, vals in full["absorption"].evolution.measurements_by_label.items() if label.startswith("phys_dim_"))


def test_fixed_dimensions_still_record_normalized_edges(tmp_path):
    runner, (system, ttn_config), path = molecular_problem("methylene_blue", tmp_path)
    run = runner(system, ttn_config=ttn_config, **NO_GROWTH, bath_path=path, temp_K=0, backend="numpy", evolve_times_by_mode={"absorption": [0, 0.1, 0.2]})["absorption"].evolution
    np.testing.assert_array_equal(run.measurements_by_label[f"phys_dim_{D1}_0"], [1, 1, 1])
    np.testing.assert_allclose(run.measurements_by_label[f"fock_edge_0_{D1}_0"], 1)


@pytest.mark.parametrize(
    "backend,imaginary,offset",
    [
        ("numpy", False, 0),
        ("numpy", True, 2),
        pytest.param("cupy", False, 1, marks=pytest.mark.gpu),
    ],
)
def test_grow_matches_dense_propagation_with_the_same_expansions(backend, imaginary, offset):
    if backend == "cupy":
        cupy = pytest.importorskip("cupy")
        if cupy.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device")
    topology = TreeTopology.from_bonds(sites=["bath_osc_0"], bonds=[], root="bath_osc_0")

    def ham(dim):
        b = np.diag(np.sqrt(np.arange(1, dim, dtype=np.complex128)), 1)
        return 0.3 * np.diag(np.arange(dim, dtype=np.complex128)) + 0.7 * (b + b.conj().T)

    # Nonunit norm detects accidental use of raw projector expectations as probabilities.
    initial = np.zeros(2 + offset, dtype=np.complex128)
    initial[1] = 0.2
    tns = TreeTNS.from_product_state(topology, {"bath_osc_0": initial})
    tno = TreeTNO(topology, {"bath_osc_0": ham(len(initial))[None]})
    times = [0.0, 0.04, 0.09, 0.15]
    threshold = 1e-9
    run = evolve(
        tns,
        tno,
        evolve_times=times,
        site_ops=build_fock_site_ops(_branch(len(initial)), fock_edge_offset=offset),
        adaptive_basis_hook=make_fock_grow_hook({"bath_osc_0": lambda dim: ham(dim)[None]}, FockGrowth(thresh=threshold, offset=offset, step=1)),
        sites_to_record_phys_dims=["bath_osc_0"],
        imaginary_time=imaginary,
        normalize_after_step=imaginary,
        backend=backend,
    )

    exact = initial.copy()
    dims, edge, occupation = [], [], []
    for step, time in enumerate(times):
        dims.append(len(exact))
        edge.append(abs(exact[-1 - offset]) ** 2 / np.vdot(exact, exact).real)
        occupation.append(np.vdot(exact, np.arange(len(exact)) * exact))
        if step + 1 < len(times):
            if edge[-1] > threshold:
                exact = np.pad(exact, (0, 1))
            factor = -1 if imaginary else -1j
            exact = hermitian_exponential(ham(len(exact)), factor * (times[step + 1] - time)) @ exact
            if imaginary:
                exact /= np.linalg.norm(exact)

    np.testing.assert_array_equal(dims, np.array([2, 3, 4, 5]) + offset)
    np.testing.assert_array_equal(run.measurements_by_label["phys_dim_bath_osc_0"], dims)
    np.testing.assert_allclose(run.measurements_by_label[f"fock_edge_{offset}_bath_osc_0"], edge, atol=1e-12)
    np.testing.assert_allclose(run.measurements_by_label["fock_occ_bath_osc_0"], occupation, atol=1e-12)
    np.testing.assert_allclose(to_numpy(run.latest_tns.site_tensors["bath_osc_0"]).ravel(), exact, atol=1e-12)
    assert is_cupy_array(run.latest_tns.site_tensors["bath_osc_0"]) == (backend == "cupy")
    assert is_cupy_array(run.tno.site_tensors["bath_osc_0"]) == (backend == "cupy")
