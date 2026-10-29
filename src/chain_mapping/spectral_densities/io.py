import json
from pathlib import Path

import h5py

from .core import SDMatrix


def save_sd_mat(sd_mat: SDMatrix, output_path, *, overwrite=False):
    """Write one SDMatrix to HDF5."""
    metadata_json = json.dumps(sd_mat.metadata, allow_nan=False)
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_path, "w" if overwrite else "x") as f:
        f.attrs["metadata_json"] = metadata_json
        f["freqs"] = sd_mat.freqs
        f.create_dataset("coords", data=sd_mat.coords, dtype=h5py.string_dtype("utf-8"))
        f.create_dataset("sd_mat", data=sd_mat.vals, compression="gzip", shuffle=True)
    return output_path


def load_sd_mat(path):
    """Read one unthermalized SDMatrix, preserving coordinate order and metadata."""
    with h5py.File(Path(path).expanduser(), "r") as f:
        required = {"freqs", "coords", "sd_mat"}
        if not required <= set(f):
            raise ValueError(f"Missing required SD datasets: {sorted(required - set(f))}.")
        return SDMatrix(f["freqs"][...], f["sd_mat"][...], tuple(f["coords"].asstr()[...]), metadata=json.loads(f.attrs.get("metadata_json", "{}")))
