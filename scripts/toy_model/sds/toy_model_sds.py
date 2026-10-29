#!/usr/bin/env python3

from pathlib import Path

import numpy as np

from chain_mapping import SD, SDMatrix, save_sd_mat
from chain_mapping.chain_coeffs import correlation_mask
from chain_mapping.shared.constants import HARTREE_TO_CM1
from molecular_systems.lvc.molecules import TOY_MODEL as SYSTEM
from molecular_systems.lvc.molecules import TOY_MODEL_BLOCKS as BLOCKS

coords = SYSTEM.coords


def example_sds() -> SDMatrix:
    """
    Coordinate order: (S1, S2, S3, S1_S2, S1_S3, S2_S3)
    In 3x3 block form:

        J(w) = j(w) * [ C(w)        0     ]
                      [  0      0.1 * C(w) ]

    j(w) = pi * w * exp(-w / wc)
    diag(C)=1, offdiag(C)=rho(w),
    rho(w) = J_ij(w) / sqrt(J_ii(w) * J_jj(w)) = 0.2 + 0.2 * w / (w + wc)
    """
    freqs = np.linspace(0.0, 2500.0, 501) / HARTREE_TO_CM1
    sd_mat = SDMatrix(freqs, np.zeros((len(coords), len(coords), len(freqs))), coords)
    for coord in coords:
        sd = SD.from_spec(freqs, shape="ohmic", cutoff_cm1=150.0, huang_rhys=1e0 if "_" not in coord else 1e-1)
        sd_mat = sd_mat.add(coord, sd)
    rho = 0.2 + 0.2 * freqs / (freqs + 150.0 / HARTREE_TO_CM1)
    correlation = (1.0 - rho) * np.eye(len(coords))[:, :, None] + rho
    correlation *= correlation_mask(coords, BLOCKS)[:, :, None]
    amplitudes = np.sqrt(np.einsum("iif->if", sd_mat.vals))
    vals = correlation * amplitudes[:, None, :] * amplitudes[None, :, :]
    return SDMatrix(freqs, vals, coords, metadata=sd_mat.metadata)


def main():
    source_path = Path(__file__).resolve().parent / "sd_mat.h5"
    save_sd_mat(example_sds(), source_path, overwrite=True)


if __name__ == "__main__":
    main()
    print('Done')
