#!/usr/bin/env python3
"""Convert the flat CI handoff (ci_allowed_sds_and_means.h5) to sd_mat.h5.

The zero-frequency sample is dropped and cross-irrep SDs are zero.
"""

import json
from pathlib import Path

import h5py
import numpy as np

from chain_mapping import SDMatrix, save_sd_mat

STATES = ("Qx", "Qy", "Bx", "By")
COORDS = ("Qx", "Qy", "Bx", "By", "Qx_Qy", "Bx_By", "Qx_Bx", "Qx_By", "Qy_Bx", "Qy_By")


def coord_from_name(name):
    """'H_Qy_Qx' -> 'Qx_Qy'; 'H_Qx_Qx' -> 'Qx'."""
    a, b = sorted(name.removeprefix("H_").split("_"), key=STATES.index)
    return a if a == b else f"{a}_{b}"


def main():
    directory = Path(__file__).resolve().parent
    input_path = directory / "ci_allowed_sds_and_means.h5"
    output_path = directory / "sd_mat.h5"

    with h5py.File(input_path, "r") as f:
        freqs = f["angular_frequency_au"][1:]
        vals = np.zeros((len(COORDS), len(COORDS), len(freqs)))
        for name in f:
            if name.startswith("J_au_"):
                a, b = (COORDS.index(coord_from_name(c)) for c in name.removeprefix("J_au_").split("__"))
                vals[a, b] = vals[b, a] = f[name][1:]
        source_metadata = {k: v.tolist() if isinstance(v, np.ndarray) else v.item() if isinstance(v, np.generic) else v for k, v in f.attrs.items()}

    metadata = {
        "source_file": input_path.name,
        "source_metadata": source_metadata,
        "bath_symmetry": "porphin",
        "zero_frequency_policy": "zero sample omitted; positive-frequency trapezoidal rule",
    }
    save_sd_mat(SDMatrix(freqs, vals, COORDS, metadata=metadata), output_path, overwrite=True)
    print(json.dumps({"output": str(output_path), "frames": source_metadata["frame_count"]}))


if __name__ == "__main__":
    main()
