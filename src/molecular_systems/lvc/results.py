import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from treetn import EvolutionRun, load_evolution_run, save_evolution_run
from treetn.backend import is_cupy_array, to_numpy
from treetn.dynamics.hdf5 import RESERVED_DATASET_NAMES


@dataclass(frozen=True)
class AIERunResult:
    """Result and metadata for one AIE propagation mode."""

    evolution: EvolutionRun
    run_mode: str
    model_name: str
    config: Mapping[str, Any]
    energy_ref: float
    bath_path: Path | None = None
    source_mode: str | None = None
    resume_from: Path | None = None
    extra_metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AIEResumeData:
    """Loaded AIE output data needed to extend a previous run."""

    path: Path
    evolution: EvolutionRun
    metadata: dict[str, Any]

    @property
    def final_time(self) -> float:
        return float(self.evolution.times[-1])

    @property
    def run_mode(self) -> str:
        return str(self.metadata["run_mode"])

    def source_mode(self, *, fallback: str = "absorption") -> str:
        """Return the stored source mode, otherwise 'fallback'."""
        return str(self.metadata.get("source_mode", fallback))


def _read_metadata_group(group: h5py.Group) -> dict[str, Any]:
    """Read 'group' into nested dicts, decoding strings."""
    metadata: dict[str, Any] = {}
    for key, item in group.items():
        if isinstance(item, h5py.Group):
            metadata[str(key)] = _read_metadata_group(item)
        else:
            metadata[str(key)] = item.asstr()[()] if item.dtype.kind == "O" else item[()]
    return metadata


def _write_metadata_group(group: h5py.Group, metadata: Mapping[str, Any]) -> None:
    """Write nested mappings as HDF5 groups and datasets, omitting None values."""
    for key, val in metadata.items():
        if val is None:
            continue
        if isinstance(val, Mapping):
            _write_metadata_group(group.create_group(str(key)), val)
            continue
        if isinstance(val, Path):
            val = str(val)
        group[str(key)] = to_numpy(val) if is_cupy_array(val) else val


def load_aie_measurements(path: str | Path) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Return the times, measurement series and metadata of a saved AIE run."""
    with h5py.File(path, "r") as h5_file:
        data = h5_file["evolution/data"]
        times = np.asarray(data["times"], dtype=np.float64)
        measurements = {str(key): np.asarray(item) for key, item in data.items() if key not in RESERVED_DATASET_NAMES and isinstance(item, h5py.Dataset)}
        metadata = _read_metadata_group(h5_file["metadata"])
    return times, measurements, metadata


def load_aie_schmidt(path: str | Path) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, str]]:
    """Return the Schmidt times, the Schmidt spectra by site and the parent of each site of a saved AIE run."""
    with h5py.File(path, "r") as h5_file:
        data = h5_file["evolution/data"]
        times = np.asarray(data["schmidt_times"][()])
        spectra = {str(site): np.asarray(dataset[()]) for site, dataset in data["schmidt_coeffs"].items()}
        bonds = h5_file.get("evolution/latest_tns/topology/bonds")
        parent_by_site = {} if bonds is None else {child: parent for parent, child in bonds.asstr()[()]}
    return times, spectra, parent_by_site


def _resolve_resume_path(resume_path: str | Path) -> Path:
    path = Path(resume_path).expanduser().resolve()
    if path.is_dir():
        raise ValueError(f"Resume path must be an HDF5 file, not a directory: {path}")
    if not path.exists():
        raise ValueError(f"Resume path does not exist: {path}")
    return path


def load_aie_resume_data(resume_path: str | Path) -> AIEResumeData:
    """Load an evolution run and AIE metadata from an HDF5 file."""
    resolved_path = _resolve_resume_path(resume_path)
    evolution = load_evolution_run(resolved_path)
    with h5py.File(resolved_path, "r") as h5_file:
        if "metadata" not in h5_file:
            raise ValueError("Resume HDF5 file is missing /metadata.")
        metadata = _read_metadata_group(h5_file["metadata"])
    return AIEResumeData(path=resolved_path, evolution=evolution, metadata=metadata)


def _build_aie_run_metadata(result: AIERunResult) -> dict[str, Any]:
    """Merge the configuration, extra metadata and run settings of one AIE run."""
    metadata = {**result.config, **result.extra_metadata}
    run_settings = {
        "run_mode": result.run_mode,
        "model": result.model_name,
        "energy_ref": result.energy_ref,
        "bath_path": result.bath_path,
        "source_mode": result.source_mode,
        "resume_from": result.resume_from,
    }
    metadata.update({key: val for key, val in run_settings.items() if val is not None})
    return metadata


def _save_aie_h5(evolution: EvolutionRun, metadata: Mapping[str, Any], path: Path) -> None:
    """Write a complete, resumable AIE HDF5 file at 'path', replacing any previous file atomically."""
    temp_path = path.with_name(f".{path.name}.tmp")
    temp_path.unlink(missing_ok=True)
    try:
        save_evolution_run(evolution, temp_path)
        with h5py.File(temp_path, "a") as h5_file:
            _write_metadata_group(h5_file.create_group("metadata"), metadata)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def save_aie_ckpt(h5_path: str | Path, time: float) -> Path:
    """Keep the current file at 'h5_path' as '<stem>_t<time>.h5', replacing an older checkpoint of that time."""
    h5_path = Path(h5_path)
    ckpt_path = h5_path.with_name(f"{h5_path.stem}_t{np.format_float_positional(float(time), trim='-')}{h5_path.suffix}")
    temp_path = ckpt_path.with_name(f".{ckpt_path.name}.tmp")
    temp_path.unlink(missing_ok=True)
    # Files are only ever replaced, never modified in place, so a hard link is a stable copy.
    os.link(h5_path, temp_path)
    os.replace(temp_path, ckpt_path)
    return ckpt_path


def _write_info_txt(path: Path, header: Mapping[str, Any], sections: Mapping[str, Mapping[str, Any]]) -> None:
    """Write 'header' entries, then each non-empty section with its entries sorted by key."""
    lines = [f"{key}: {val}" for key, val in header.items()]
    for title, entries in sections.items():
        if entries:
            lines += ["", f"{title}:", *(f"  {key}: {entries[key]}" for key in sorted(entries))]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_output_paths(result: AIERunResult, run_dir: Path) -> dict[str, Path]:
    """Return the paths 'save_aie_run_outputs' writes for 'result' in 'run_dir'."""
    mode = result.run_mode
    paths = {f"{mode}_run_dir": run_dir, f"{mode}_h5": run_dir / f"{mode}.h5", f"{mode}_info_txt": run_dir / "info.txt"}
    if mode == "absorption" and "pulse" in result.evolution.measurements_by_label:
        paths[f"{mode}_driving_pulse_dat"] = run_dir / "driving_pulse.dat"
    return paths


def _workflow_output_paths(results: Mapping[str, AIERunResult], output_dir: Path) -> dict[str, Path]:
    paths = {"output_dir": output_dir, "info_txt": output_dir / "info.txt"}
    for result in results.values():
        paths.update(_run_output_paths(result, output_dir / result.run_mode))
    return paths


def save_aie_run_outputs(result: AIERunResult, run_dir: str | Path) -> dict[str, Path]:
    """Write one AIE mode's HDF5 file, driving-pulse table and 'info.txt' into 'run_dir'."""
    run_dir = Path(run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    mode = result.run_mode
    paths = _run_output_paths(result, run_dir)
    metadata = _build_aie_run_metadata(result)
    _save_aie_h5(result.evolution, metadata, paths[f"{mode}_h5"])
    if f"{mode}_driving_pulse_dat" in paths:
        measurements = result.evolution.measurements_by_label
        pulse_table = np.column_stack((result.evolution.times, measurements["pulse"], measurements["pulse_envelope"]))
        np.savetxt(paths[f"{mode}_driving_pulse_dat"], pulse_table, header="time pulse pulse_envelope")
    _write_info_txt(paths[f"{mode}_info_txt"], {"run_mode": mode}, {"metadata": metadata, "outputs": paths})
    return paths


def write_aie_workflow_info(results: Mapping[str, AIERunResult], output_dir: str | Path) -> Path:
    """Write the root 'info.txt' of a workflow whose mode outputs exist under 'output_dir'."""
    paths = _workflow_output_paths(results, Path(output_dir).expanduser().resolve())
    bath_path = next((result.bath_path for result in results.values() if result.bath_path is not None), None)
    inputs = {} if bath_path is None else {"bath_path": bath_path}
    _write_info_txt(paths["info_txt"], {"modes": ", ".join(results)}, {"inputs": inputs, "outputs": paths})
    return paths["info_txt"]


def save_aie_outputs(result: AIERunResult | Mapping[str, AIERunResult], output_dir: str | Path) -> dict[str, Path]:
    """Write each mode into '<output_dir>/<mode>/' and a root 'info.txt'."""
    output_dir = Path(output_dir).expanduser().resolve()
    results = result if isinstance(result, Mapping) else {result.run_mode: result}
    for run_result in results.values():
        save_aie_run_outputs(run_result, output_dir / run_result.run_mode)
    write_aie_workflow_info(results, output_dir)
    return _workflow_output_paths(results, output_dir)


__all__ = [
    "AIEResumeData",
    "AIERunResult",
    "load_aie_measurements",
    "load_aie_resume_data",
    "load_aie_schmidt",
    "save_aie_ckpt",
    "save_aie_outputs",
    "save_aie_run_outputs",
    "write_aie_workflow_info",
]
