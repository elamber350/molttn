import numpy as np

from chain_mapping import SDMatrix
from molecular_systems.lvc.molecules import METHYLENE_BLUE


def methylene_blue_sds(scales=(1.0, 1.4, 0.5, 0.8)):
    freqs = np.arange(1, 7) * 0.0005
    d1, d2, cross, coup = (scale * freqs * np.exp(-freqs / 0.002) for scale in scales)
    zero = np.zeros_like(freqs)
    return SDMatrix(freqs, [
        [d1, cross, zero],
        [cross, d2, zero],
        [zero, zero, coup],
    ], METHYLENE_BLUE.coords)
