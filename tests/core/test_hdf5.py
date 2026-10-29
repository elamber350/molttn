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
    topology = TreeTopology.from_bonds(
        sites=("root", "leaf"),
        bonds=(("root", "leaf"),),
        root="root",
    )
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


def _assert_same_tree_tns(actual: TreeTNS, expected: TreeTNS) -> None:
    assert actual.topology.root == expected.topology.root
    assert actual.topology.sites == expected.topology.sites
    assert actual.topology.bonds() == expected.topology.bonds()
    for site in expected.topology.sites:
        np.testing.assert_allclose(actual.site_tensors[site], expected.site_tensors[site])


def _assert_same_tree_tno(actual: TreeTNO, expected: TreeTNO) -> None:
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

    _assert_same_tree_tns(load_tree_tns(path), tns)
    _assert_same_tree_tno(load_tree_tno(path), tno)

    with h5py.File(path, "r") as h5_file:
        assert h5_file["tns"].attrs["kind"] == "TreeTNS"
        assert h5_file["tno"].attrs["kind"] == "TreeTNO"
        assert "topology" in h5_file["tns"]
        assert "site_tensors" in h5_file["tno"]
        for kind in ("tns", "tno"):
            tensors = h5_file[f"{kind}/site_tensors"]
            assert tuple(dataset.attrs["site"] for dataset in tensors.values()) == tns.topology.sites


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

    _assert_same_tree_tns(loaded.latest_tns, run.latest_tns)
    _assert_same_tree_tno(loaded.tno, run.tno)
    np.testing.assert_allclose(loaded.times, run.times)
    assert loaded.measurements_by_label.keys() == run.measurements_by_label.keys()
    for label, vals in run.measurements_by_label.items():
        np.testing.assert_allclose(loaded.measurements_by_label[label], vals)
    assert loaded.schmidt_hist is not None
    np.testing.assert_allclose(loaded.schmidt_hist[0], run.schmidt_hist[0])
    np.testing.assert_allclose(loaded.schmidt_hist[1]["leaf"], run.schmidt_hist[1]["leaf"])
    assert float(loaded.metadata["dt"]) == 1.0
    with h5py.File(path, "r") as h5_file:
        assert "data" not in h5_file
        assert "checkpoint" not in h5_file
        assert "tno" in h5_file["evolution"]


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
    assert combined.latest_tns is continuation.latest_tns
    assert combined.tno is continuation.tno
    assert combined.metadata == {"shared": "continuation", "first": True, "second": True}


@pytest.mark.parametrize("network_kind", ["tns", "tno"])
def test_legacy_network_kind_is_rejected(tmp_path: Path, network_kind: str) -> None:
    tns, tno = _build_tree_pair()
    path = tmp_path / "legacy.h5"
    if network_kind == "tns":
        save_tree_tns(tns, path)
        loader, legacy_kind = load_tree_tns, "TreeMPS"
    else:
        save_tree_tno(tno, path)
        loader, legacy_kind = load_tree_tno, "TreeMPO"
    with h5py.File(path, "a") as h5_file:
        h5_file[network_kind].attrs["kind"] = legacy_kind
    with pytest.raises(ValueError, match=f"Expected Tree{network_kind.upper()} group"):
        loader(path)


def test_legacy_evolution_layout_is_rejected(tmp_path: Path) -> None:
    tns, tno = _build_tree_pair()
    path = tmp_path / "legacy_evolution.h5"
    run = EvolutionRun(latest_tns=tns, tno=tno, times=np.array([0.0]), measurements_by_label={})
    save_evolution_run(run, path)
    with h5py.File(path, "a") as h5_file:
        assert h5_file["evolution/latest_tns"].attrs["kind"] == "TreeTNS"
        assert h5_file["evolution/tno"].attrs["kind"] == "TreeTNO"
        h5_file.move("evolution/latest_tns", "evolution/final_mps")
        h5_file.move("evolution/tno", "evolution/mpo")
    with pytest.raises(ValueError, match="Missing TreeTNS group: evolution/latest_tns"):
        load_evolution_run(path)
