from __future__ import annotations

import importlib
import inspect


def test_backend_package_exposes_backend_api() -> None:
    import treetn.backend as backend

    assert set(backend.__all__) == {
        "Array",
        "BackendFallbackWarning",
        "BackendName",
        "ResolvedBackendName",
        "array_module",
        "is_cupy_array",
        "normalize_backend_name",
        "resolve_backend",
        "array_to_backend",
        "to_numpy",
    }
    assert not hasattr(backend, "is_gpu_array")


def test_treetn_root_import_exposes_core_api() -> None:
    import treetn
    import treetn.dynamics as dynamics
    import treetn.networks as networks

    assert callable(treetn.evolve)
    assert tuple(inspect.signature(treetn.evolve).parameters)[:2] == ("tns", "tno")
    assert "latest_tns" in treetn.EvolutionRun.__dataclass_fields__
    assert "final_mps" not in treetn.EvolutionRun.__dataclass_fields__
    assert "mpo" not in treetn.EvolutionRun.__dataclass_fields__
    for name in ("TreeTNS", "TreeTNO", "SiteOp", "compute_site_op_expect_vals", "save_tree_tns", "load_tree_tns", "save_tree_tno", "load_tree_tno"):
        assert getattr(treetn, name) is getattr(networks, name)
        assert name in treetn.__all__
        assert name in networks.__all__
    for name in ("TreeMPS", "TreeMPO", "save_tree_mps", "load_tree_mps", "save_tree_mpo", "load_tree_mpo", "validate_mps_mpo_compatibility"):
        assert not hasattr(treetn, name)
        assert not hasattr(networks, name)
    assert inspect.signature(treetn.evolve).parameters["backend"].default == "auto"
    assert "evolve_times" in inspect.signature(treetn.evolve).parameters
    assert "dt" not in inspect.signature(treetn.evolve).parameters
    assert "nsteps" not in inspect.signature(treetn.evolve).parameters
    assert "site_ops" in inspect.signature(treetn.evolve).parameters
    assert "schmidt_times" in inspect.signature(treetn.evolve).parameters
    assert "measurements_by_label" in treetn.EvolutionRun.__dataclass_fields__
    assert "schmidt_hist" in treetn.EvolutionRun.__dataclass_fields__
    assert "tno" in treetn.EvolutionRun.__dataclass_fields__
    assert treetn.TreeTopology is networks.TreeTopology
    assert treetn.concatenate_evolution_runs is dynamics.concatenate_evolution_runs
    assert treetn.save_evolution_run is dynamics.save_evolution_run
    assert treetn.load_evolution_run is dynamics.load_evolution_run
    assert treetn.validate_tns_tno_compatibility is networks.validate_tns_tno_compatibility
    for removed_name in (
        "EvolutionResult",
        "TreeCheckpoint",
        "load_evolution_result",
        "load_resumable_evolution",
        "load_tree_checkpoint",
        "save_evolution_result",
        "save_resumable_evolution",
        "save_tree_checkpoint",
    ):
        assert not hasattr(treetn, removed_name)


def test_support_modules_import() -> None:
    for module_name in (
        "treetn.networks.hdf5",
        "treetn.networks.measurements",
        "treetn.dynamics.schmidt",
        "treetn.dynamics.results",
        "treetn.algorithms.tree1tdvp",
        "treetn.networks.environments",
        "treetn.networks.effective_hams",
    ):
        importlib.import_module(module_name)
