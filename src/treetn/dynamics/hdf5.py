from collections.abc import Mapping
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from ..backend import to_numpy
from ..networks import TreeTNO, TreeTNS, load_tree_tno, load_tree_tns, save_tree_tno, save_tree_tns
from .results import EvolutionRun

RESERVED_DATASET_NAMES = {"times", "schmidt_times", "schmidt_coeffs"}


def _metadata_attr_val(val: Any) -> Any:
    if isinstance(val, Path):
        return str(val)
    if val is None:
        return "None"
    if isinstance(val, str) or np.isscalar(val):
        return val
    try:
        return np.asarray(val)
    except Exception:
        return str(val)


def _write_metadata_attrs(group: Any, metadata: Mapping[str, Any]) -> None:
    for key, val in metadata.items():
        group.attrs[str(key)] = _metadata_attr_val(val)


def _read_metadata_attrs(group: Any) -> dict[str, Any]:
    return {str(key): val for key, val in group.attrs.items()}


def _child_name(val: object, *, label: str) -> str:
    name = str(val)
    if not name or "/" in name:
        raise ValueError(f"{label} must be a non-empty HDF5 child name, got {name!r}.")
    return name


def _group_name(group: str) -> str:
    name = str(group).strip("/")
    if not name:
        raise ValueError("group must name an HDF5 group below the file root.")
    return name


def _evolution_data(run: EvolutionRun) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray]]:
    times = to_numpy(run.times, dtype=np.float64)
    if times.ndim != 1 or times.size == 0:
        raise ValueError(f"Evolution times must be non-empty 1D array, got shape={times.shape}.")

    measurements: dict[str, np.ndarray] = {}
    for raw_label, raw_vals in run.measurements_by_label.items():
        label = _child_name(raw_label, label="Measurement label")
        if label in RESERVED_DATASET_NAMES:
            raise ValueError(f"Measurement label {label!r} is reserved by the evolution HDF5 schema.")
        vals = to_numpy(raw_vals)
        if vals.ndim == 0 or vals.shape[0] != times.size:
            raise ValueError(f"Measurement {label!r} has leading shape {vals.shape[:1]}, expected {times.shape[:1]} to match times.")
        measurements[label] = vals

    if run.schmidt_hist is None:
        return times, measurements, np.asarray([], dtype=np.float64), {}

    raw_schmidt_times, raw_schmidt_coeffs = run.schmidt_hist
    schmidt_times = to_numpy(raw_schmidt_times, dtype=np.float64)
    if schmidt_times.ndim != 1:
        raise ValueError(f"Schmidt times must be a 1D array, got shape={schmidt_times.shape}.")

    schmidt_coeffs: dict[str, np.ndarray] = {}
    for raw_site, raw_coeffs in raw_schmidt_coeffs.items():
        site = _child_name(raw_site, label="Schmidt site")
        coeffs = to_numpy(raw_coeffs)
        if coeffs.ndim == 0 or coeffs.shape[0] != schmidt_times.size:
            raise ValueError(f"Schmidt coefficients for {site!r} have leading shape {coeffs.shape[:1]}, expected {schmidt_times.shape[:1]} to match Schmidt times.")
        schmidt_coeffs[site] = coeffs
    return times, measurements, schmidt_times, schmidt_coeffs


def _write_evolution_data(group: Any, times: np.ndarray, measurements: dict[str, np.ndarray], schmidt_times: np.ndarray, schmidt_coeffs: dict[str, np.ndarray]) -> None:
    """Write evolution histories into an empty HDF5 group."""
    group.create_dataset("times", data=times)
    for label, vals in measurements.items():
        group.create_dataset(label, data=vals)
    group.create_dataset("schmidt_times", data=schmidt_times)
    schmidt_group = group.create_group("schmidt_coeffs")
    for site, coeffs in schmidt_coeffs.items():
        schmidt_group.create_dataset(site, data=coeffs)


def _load_evolution_data(group: Any, *, latest_tns: TreeTNS, tno: TreeTNO) -> EvolutionRun:
    """Load an evolution run from an open HDF5 data group and its networks."""
    if "times" not in group:
        raise ValueError("Evolution HDF5 data is missing times.")
    times = np.asarray(group["times"][()], dtype=np.float64)
    measurements = {str(key): np.array(item[()], copy=True) for key, item in group.items() if key not in RESERVED_DATASET_NAMES and not hasattr(item, "keys")}
    schmidt_times = np.asarray(group["schmidt_times"][()], dtype=np.float64) if "schmidt_times" in group else np.asarray([], dtype=np.float64)
    schmidt_coeffs = {str(site): np.array(item[()], copy=True) for site, item in group.get("schmidt_coeffs", {}).items() if not hasattr(item, "keys")}
    schmidt_hist = (schmidt_times, schmidt_coeffs) if schmidt_times.size or schmidt_coeffs else None
    run = EvolutionRun(latest_tns=latest_tns, tno=tno, times=times, measurements_by_label=measurements, schmidt_hist=schmidt_hist)
    _evolution_data(run)
    return run


def save_evolution_run(run: EvolutionRun, output_path: str | Path, *, metadata: Mapping[str, Any] | None = None, group: str = "evolution") -> Path:
    resolved_path = Path(output_path).expanduser().resolve()
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    group = _group_name(group)
    if not isinstance(run.latest_tns, TreeTNS):
        raise ValueError("EvolutionRun.latest_tns must be a TreeTNS.")
    if not isinstance(run.tno, TreeTNO):
        raise ValueError("EvolutionRun.tno must be a TreeTNO.")
    data = _evolution_data(run)
    with h5py.File(resolved_path, "a") as h5_file:
        if group in h5_file:
            del h5_file[group]
        run_group = h5_file.create_group(group)
        _write_metadata_attrs(run_group, {**run.metadata, **(metadata or {})})
        _write_evolution_data(run_group.create_group("data"), *data)
    save_tree_tns(run.latest_tns, resolved_path, group=f"{group}/latest_tns")
    save_tree_tno(run.tno, resolved_path, group=f"{group}/tno")
    return resolved_path


def load_evolution_run(path: str | Path, *, group: str = "evolution") -> EvolutionRun:
    resolved_path = Path(path).expanduser().resolve()
    group = _group_name(group)
    latest_tns = load_tree_tns(resolved_path, group=f"{group}/latest_tns")
    tno = load_tree_tno(resolved_path, group=f"{group}/tno")
    with h5py.File(resolved_path, "r") as h5_file:
        run_group = h5_file[group]
        run = _load_evolution_data(run_group["data"], latest_tns=latest_tns, tno=tno)
        run.metadata = _read_metadata_attrs(run_group)
        return run


__all__ = ["RESERVED_DATASET_NAMES", "load_evolution_run", "save_evolution_run"]
