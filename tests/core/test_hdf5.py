from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from treetn import (
    EvolutionRun,
    TreeTNO,
    TreeTNS,
    TreeTopology,
    concatenate_evolution_runs,
    load_evolution_run,
    load_tree_tno,
    load_tree_tns,
    save_evolution_run,
    save_tree_tno,
    save_tree_tns,
)


def _build_tree_pair() -> tuple[TreeTNS, TreeTNO]:
    topology = TreeTopology.from_bonds(sites=("root", "leaf"), bonds=(("root", "leaf"),), root="root")
    rng = np.random.default_rng(42)
    tns = TreeTNS(
        topology=topology,
        site_tensors={
            "root": rng.normal(size=(1, 2, 2)) + 1j * rng.normal(size=(1, 2, 2)),
            "leaf": rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3)),
        },
    )
    tno = TreeTNO(
        topology=topology,
        site_tensors={
            "root": rng.normal(size=(1, 2, 2, 2)) + 1j * rng.normal(size=(1, 2, 2, 2)),
            "leaf": rng.normal(size=(2, 3, 3)) + 1j * rng.normal(size=(2, 3, 3)),
        },
    )
    return tns, tno


def _assert_same_network(actual: TreeTNS | TreeTNO, expected: TreeTNS | TreeTNO) -> None:
    assert actual.topology.root == expected.topology.root
    assert actual.topology.sites == expected.topology.sites
    assert actual.topology.bonds() == expected.topology.bonds()
    for site in expected.topology.sites:
        np.testing.assert_allclose(actual.site_tensors[site], expected.site_tensors[site])


def test_tree_tns_and_tno_round_trip_through_hdf5(tmp_path: Path) -> None:
    tns, tno = _build_tree_pair()
    path = tmp_path / "tree_networks.h5"
    assert save_tree_tns(tns, path) == path.resolve()
    assert save_tree_tno(tno, path) == path.resolve()
    _assert_same_network(load_tree_tns(path), tns)
    _assert_same_network(load_tree_tno(path), tno)


def test_evolution_run_round_trip_through_hdf5(tmp_path: Path) -> None:
    tns, tno = _build_tree_pair()
    path = tmp_path / "evolution.h5"
    run = EvolutionRun(
        latest_tns=tns,
        tno=tno,
        times=np.array([0.0, 1.0]),
        measurements_by_label={"population": np.array([1.0, 0.75]), "correlation": np.array([1.0, 0.5j])},
        schmidt_hist=(np.array([1.0]), {"leaf": np.array([[0.8, 0.6]])}),
    )
    assert save_evolution_run(run, path, metadata={"dt": 1.0}) == path.resolve()
    loaded = load_evolution_run(path)
    _assert_same_network(loaded.latest_tns, run.latest_tns)
    _assert_same_network(loaded.tno, run.tno)
    np.testing.assert_allclose(loaded.times, run.times)
    for label, vals in run.measurements_by_label.items():
        np.testing.assert_allclose(loaded.measurements_by_label[label], vals)
    assert loaded.schmidt_hist is not None
    np.testing.assert_allclose(loaded.schmidt_hist[0], run.schmidt_hist[0])
    np.testing.assert_allclose(loaded.schmidt_hist[1]["leaf"], run.schmidt_hist[1]["leaf"])
    assert float(loaded.metadata["dt"]) == 1.0


def test_concatenate_evolution_runs_joins_the_shared_boundary_once() -> None:
    tns, tno = _build_tree_pair()
    prev = EvolutionRun(
        latest_tns=tns,
        tno=tno,
        times=np.array([0.0, 1.0]),
        measurements_by_label={"population": np.array([1.0, 0.75]), "dropped": np.array([5.0, 6.0])},
        schmidt_hist=(np.array([1.0]), {"leaf": np.array([[0.8, 0.6]])}),
        metadata={"shared": "previous", "first": True},
    )
    continuation = EvolutionRun(
        latest_tns=tns,
        tno=tno,
        times=np.array([1.0, 2.0]),
        measurements_by_label={"population": np.array([0.75, 0.5]), "added": np.array([3, 4])},
        schmidt_hist=(np.array([2.0]), {"leaf": np.array([[0.9, 0.1]])}),
        metadata={"shared": "continuation", "second": True},
    )
    combined = concatenate_evolution_runs(prev, continuation)

    np.testing.assert_allclose(combined.times, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(combined.measurements_by_label["population"], [1.0, 0.75, 0.5])
    np.testing.assert_allclose(combined.measurements_by_label["added"], [np.nan, np.nan, 4.0])
    np.testing.assert_allclose(combined.measurements_by_label["dropped"], [5.0, 6.0, np.nan])
    assert combined.schmidt_hist is not None
    np.testing.assert_allclose(combined.schmidt_hist[0], [1.0, 2.0])
    np.testing.assert_allclose(combined.schmidt_hist[1]["leaf"], [[0.8, 0.6], [0.9, 0.1]])
    assert combined.metadata == {"shared": "continuation", "first": True, "second": True}
