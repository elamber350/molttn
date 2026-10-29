from pathlib import Path

import numpy as np

from chain_mapping import SDMatrix, save_sd_mat
from molecular_systems.lvc.molecules import METHYLENE_BLUE


def convert(mydir: Path) -> Path:
    mydir = Path(mydir).resolve()
    srcs = {("D1", "D1"): "s1.dat", ("D2", "D2"): "s2.dat", ("D1", "D2"): "cross.dat", ("D1_D2", "D1_D2"): "coup.dat"}
    coords = METHYLENE_BLUE.coords
    freqs = None
    for pair, file in srcs.items():
        data = np.loadtxt(mydir / file, ndmin=2)
        if data.shape[1] != 2:
            raise ValueError(f"{file} must contain two columns: frequency and spectral density.")
        if freqs is None:
            freqs = data[:, 0]
            vals = np.zeros((len(coords), len(coords), len(freqs)))
        elif not np.array_equal(data[:, 0], freqs):
            raise ValueError("All SDs must use the same frequency grid.")
        i, j = (coords.index(coord) for coord in pair)
        vals[i, j] = vals[j, i] = data[:, 1]

    sd_mat = SDMatrix(freqs, vals, coords, metadata={"source_files": [str(mydir / file) for file in srcs.values()]})
    return save_sd_mat(sd_mat, mydir / "sd_mat.h5", overwrite=True)


if __name__ == "__main__":
    print(f"Saved {convert(Path(__file__).resolve().parent)}")
