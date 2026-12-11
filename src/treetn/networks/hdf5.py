from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np

from ..backend import Array, to_numpy
from .tensor_product_trees import BandedTensor, TreeTNO, TreeTNS
from .topology import Site, TreeTopology


def _replace_group(parent: Any, group_name: str) -> Any:
    """Replace an HDF5 group."""
    if group_name in parent:
        del parent[group_name]
    return parent.create_group(group_name)


def _write_topology(group: Any, topology: TreeTopology) -> None:
    string_dtype = h5py.string_dtype(encoding="utf-8")
    group.attrs["root"] = topology.root

    group.create_dataset("sites", data=np.asarray(topology.sites, dtype=object), dtype=string_dtype)

    bond_data = np.asarray(topology.bonds(), dtype=object).reshape(-1, 2)
    group.create_dataset("bonds", data=bond_data, dtype=string_dtype)


def _read_topology(group: Any) -> TreeTopology:
    root = str(group.attrs["root"])
    sites = tuple(group["sites"].asstr()[()])
    bonds = tuple((str(row[0]), str(row[1])) for row in group["bonds"].asstr()[()])
    return TreeTopology.from_bonds(sites=sites, bonds=bonds, root=root)


def _write_site_tensors(group: Any, topology: TreeTopology, site_tensors: Mapping[Site, Array]) -> None:
    """Write site tensors to numbered HDF5 datasets; a BandedTensor stores its diagonals with a 'banded_offsets' attribute."""
    for idx, site in enumerate(topology.sites):
        tensor = site_tensors[site]
        banded = isinstance(tensor, BandedTensor)
        dataset = group.create_dataset(f"{idx:06d}", data=to_numpy(tensor.diagonals if banded else tensor, dtype=np.complex128))
        dataset.attrs["site"] = site
        if banded:
            dataset.attrs["banded_offsets"] = np.asarray(tensor.offsets, dtype=np.int64)


def _read_site_tensors(group: Any) -> dict[Site, np.ndarray | BandedTensor]:
    """Read site tensors from an HDF5 group."""
    site_tensors: dict[Site, np.ndarray | BandedTensor] = {}
    for dataset_name in sorted(group.keys()):
        dataset = group[dataset_name]
        if "site" not in dataset.attrs:
            raise ValueError(f"Missing site attribute on tensor dataset {dataset.name!r}.")
        site = str(dataset.attrs["site"])
        values = np.array(dataset[()], dtype=np.complex128, copy=True)
        site_tensors[site] = BandedTensor(values, tuple(dataset.attrs["banded_offsets"])) if "banded_offsets" in dataset.attrs else values
    return site_tensors


def _write_ttn(group: Any, ttn: TreeTNS | TreeTNO, *, kind: str) -> None:
    """Write a tree tensor network and its metadata to an HDF5 group."""
    group.attrs["kind"] = kind
    _write_topology(group.create_group("topology"), ttn.topology)
    _write_site_tensors(group.create_group("site_tensors"), ttn.topology, ttn.site_tensors)


def _read_ttn(group: Any, cls: type[TreeTNS] | type[TreeTNO]) -> TreeTNS | TreeTNO:
    kind = str(group.attrs.get("kind", cls.__name__))
    if kind != cls.__name__:
        raise ValueError(f"Expected {cls.__name__} group, got {kind!r}.")
    topology = _read_topology(group["topology"])
    return cls(topology=topology, site_tensors=_read_site_tensors(group["site_tensors"]))


def _save_ttn(ttn: TreeTNS | TreeTNO, output_path: str | Path, *, group: str, kind: str) -> Path:
    resolved_path = Path(output_path).expanduser().resolve()
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(resolved_path, "a") as h5_file:
        _write_ttn(_replace_group(h5_file, group), ttn, kind=kind)
    return resolved_path


def _load_ttn(path: str | Path, *, group: str, cls: type[TreeTNS] | type[TreeTNO]) -> Any:
    resolved_path = Path(path).expanduser().resolve()
    with h5py.File(resolved_path, "r") as h5_file:
        if group not in h5_file:
            raise ValueError(f"Missing {cls.__name__} group: {group}")
        return _read_ttn(h5_file[group], cls)


def save_tree_tns(tns: TreeTNS, output_path: str | Path, *, group: str = "tns") -> Path:
    return _save_ttn(tns, output_path, group=group, kind="TreeTNS")


def load_tree_tns(path: str | Path, *, group: str = "tns") -> TreeTNS:
    return _load_ttn(path, group=group, cls=TreeTNS)


def save_tree_tno(tno: TreeTNO, output_path: str | Path, *, group: str = "tno") -> Path:
    return _save_ttn(tno, output_path, group=group, kind="TreeTNO")


def load_tree_tno(path: str | Path, *, group: str = "tno") -> TreeTNO:
    return _load_ttn(path, group=group, cls=TreeTNO)


__all__ = ["load_tree_tno", "load_tree_tns", "save_tree_tno", "save_tree_tns"]
