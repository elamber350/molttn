import json
from pathlib import Path

import h5py
import numpy as np

from ..shared.validation import validate
from .coefficients import Bath, ChainCoeffs


def save_bath(bath: Bath, output_path: str | Path, *, overwrite: bool = False) -> Path:
    """Write a labeled bath in atomic units, refusing overwrites by default."""
    output_path = Path(output_path).expanduser().resolve()
    metadata_json = json.dumps(bath.metadata, allow_nan=False)
    strings = h5py.string_dtype("utf-8")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_path, "w" if overwrite else "x") as handle:
        handle.attrs["correlation_blocks"] = json.dumps(bath.correlation_blocks)
        handle.attrs["metadata_json"] = metadata_json
        handle.create_dataset("anchors", data=[record.anchor for record in bath.chains], dtype=strings)
        root = handle.create_group("chains")
        for record in bath.chains:
            group = root.create_group(record.anchor)
            group["temp_K"] = record.temp_K
            group.create_dataset("gauge", data=record.gauge, dtype=strings)
            group["ose_prof"] = record.ose_prof
            group["nnc_prof"] = record.nnc_prof
            group.create_dataset("lrc_coords", data=record.lrc_coords, dtype=strings)
            group["lrc_profs"] = np.asarray(record.lrc_profs).reshape(len(record.lrc_coords), len(record.ose_prof))
    return output_path


def load_bath(path: str | Path, *, temp_K: float | None = None) -> Bath:
    """Load and validate labeled bath data, dimensions and temperature."""
    if temp_K is not None:
        temp_K = validate(temp_K, ge=0, name="temp_K")
    with h5py.File(Path(path).expanduser(), "r") as handle:
        blocks = json.loads(handle.attrs["correlation_blocks"])
        anchors = tuple(handle["anchors"].asstr()[...])
        if len(set(anchors)) != len(anchors) or set(anchors) != set(handle["chains"]):
            raise ValueError("Anchors must identify every stored chain exactly once.")
        chains = []
        for anchor in anchors:
            group = handle["chains"][anchor]
            lrc_coords = tuple(group["lrc_coords"].asstr()[...])
            ose_prof, nnc_prof, lrc_profs = group["ose_prof"][...], group["nnc_prof"][...], group["lrc_profs"][...]
            chain_temp_K = float(group["temp_K"][()])
            chains.append(ChainCoeffs(anchor, ose_prof, nnc_prof, tuple(lrc_profs), temp_K=chain_temp_K, gauge=group["gauge"].asstr()[()], lrc_coords=lrc_coords))
        bath = Bath(tuple(chains), metadata=json.loads(handle.attrs["metadata_json"]), correlation_blocks=blocks)
        if temp_K is not None and bath.temp_K is not None and not np.isclose(temp_K, bath.temp_K, rtol=1e-10, atol=1e-10):
            raise ValueError(f"Temperature mismatch: expected {temp_K}, got {bath.temp_K}.")
        return bath
