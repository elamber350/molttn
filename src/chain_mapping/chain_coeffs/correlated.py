from collections.abc import Mapping, Sequence

import numpy as np

from ..shared.constants import SD_MATRIX_RTOL
from ..shared.validation import normalize_gauge, validate
from .coefficients import ChainCoeffs
from .recurrence import build_chain


def factor_sd_matrix(sd_mat, *, gauge: str = "cholesky", rtol: float = SD_MATRIX_RTOL) -> np.ndarray:
    """Return a semidefinite spectral-density matrix factor with a nonnegative diagonal.

    Gauges:
        cholesky: lower-triangular L; first source's chain can couple to every later source.
        symmetric: L = D^1/2 R^1/2 with D = diag(J) and R the correlation matrix. Generalizes the 2-source construction in J. Chem. Phys. 155, 144112 (2021).

    Args:
        sd_mat: Real array with shape (source, source, frequency).
        gauge: Factor gauge.
        rtol: Relative tolerance for symmetry, positive semidefiniteness, discarding small factorization contributions, and reconstruction.
            At each frequency, scaled by the largest absolute matrix entry.

    Returns:
        Factors with the same shape and a fixed anchor for every column.
        Zero columns are retained.
    """
    gauge = normalize_gauge(gauge)
    sd_mat = validate(sd_mat, ndim=3, name="sd_mat")
    if sd_mat.shape[0] != sd_mat.shape[1] or 0 in sd_mat.shape:
        raise ValueError("SD matrix must have shape (source, source, frequency), with nonzero dimensions.")
    rtol = validate(rtol, ge=0, name="rtol")
    sd_mat_abs_peaks = np.max(np.abs(sd_mat), axis=(0, 1))
    tols = rtol * sd_mat_abs_peaks
    sd_mat_transpose = sd_mat.swapaxes(0, 1)
    are_not_symmetric = np.max(np.abs(sd_mat - sd_mat_transpose), axis=(0, 1)) > tols
    if np.any(are_not_symmetric):
        raise ValueError(f"SD matrix is not symmetric at frequency index {np.flatnonzero(are_not_symmetric)[0]}.")
    # Zero matrices use a unit divisor and retain zero factors.
    sd_mat_normalizers = np.where(sd_mat_abs_peaks > 0.0, sd_mat_abs_peaks, 1.0)
    symmetrized_normalized_sd_mat = (sd_mat + sd_mat_transpose) / (2 * sd_mat_normalizers)
    tol = tols / sd_mat_normalizers
    have_eigval_below_neg_tol = np.linalg.eigvalsh(np.moveaxis(symmetrized_normalized_sd_mat, -1, 0))[:, 0] < -tol
    if np.any(have_eigval_below_neg_tol):
        raise ValueError(f"SD matrix is not positive semidefinite at frequency index {np.flatnonzero(have_eigval_below_neg_tol)[0]}.")

    if gauge == "cholesky":
        factors = _cholesky_factor(symmetrized_normalized_sd_mat, tol)
    else:
        factors = _symmetric_factor(symmetrized_normalized_sd_mat, tol)

    # Include small asymmetries in the reported reconstruction bound.
    error = np.max(np.abs(sd_mat / sd_mat_normalizers - np.einsum("ikf,jkf->ijf", factors, factors)), axis=(0, 1))
    invalid = error > tol + 32 * np.finfo(float).eps * sd_mat.shape[0]
    if np.any(invalid):
        raise ValueError(f"Factorization exceeds its tolerance at frequency index {np.flatnonzero(invalid)[0]}.")
    factors *= np.sqrt(sd_mat_abs_peaks / np.pi)
    return factors


def _cholesky_factor(pos_semidef_matrix: np.ndarray, tol: np.ndarray) -> np.ndarray:
    """Construct lower-triangular L from pos semidef matrix M such that M = LL^T by iteratively subtracting off outer products of the columns of L.
    Input and output shapes are (n_block_coord, n_block_coord, freqs)."""
    residual = pos_semidef_matrix.copy()
    factors = np.zeros_like(residual)
    for col_idx in range(residual.shape[0]):
        column = residual[col_idx:, col_idx]
        active = np.max(np.abs(column), axis=0) > tol
        pivots = residual[col_idx, col_idx]
        invalid = active & (pivots <= 0)
        if np.any(invalid):
            freq_idx = np.flatnonzero(invalid)[0]
            raise ValueError(f"Unresolved semidefinite pivot at frequency index {freq_idx}, source {col_idx}.")
        factors[col_idx:, col_idx, active] = column[:, active] / np.sqrt(pivots[active])
        vector = factors[col_idx:, col_idx]
        residual[col_idx:, col_idx:] -= vector[:, None, :] * vector[None, :, :]
    return factors


def _symmetric_factor(pos_semidef_matrix: np.ndarray, tol: np.ndarray) -> np.ndarray:
    """D^1/2 R^1/2 on each frequency's support; sources without diagonal weight get zero rows and columns."""
    diag = np.einsum("iif->if", pos_semidef_matrix)
    support = diag > tol
    both = support[:, None, :] & support[None, :, :]
    scale = np.sqrt(np.where(support, diag, 1.0))
    eye = np.eye(pos_semidef_matrix.shape[0], dtype=bool)[:, :, None]
    correlation = np.where(both, pos_semidef_matrix / (scale[:, None, :] * scale[None, :, :]), eye)
    vals, vectors = np.linalg.eigh(np.moveaxis(correlation, -1, 0))
    root = np.einsum("fik,fk,fjk->ijf", vectors, np.sqrt(np.clip(vals, 0.0, None)), vectors)
    return np.where(both, scale[:, None, :] * root, 0.0)


def build_correlated_chains(freqs, factors, weights, coords: Sequence[str], *, n_coeffs: int | Mapping[str, int], temp_K: float, gauge: str = "cholesky") -> tuple[ChainCoeffs, ...]:
    """Map each factor column using the existing scalar recurrence.

    The grid can include negative thermal frequencies.
    Each column uses its same-index source as its anchor; every column must be nonzero.
    A zero array remains a channel when its continuum source is nonzero.
    Chain lengths are capped at the number of supported quadrature frequencies.
    Factors have shape (coordinate, source, frequency).
    temp_K records the temperature used to prepare the supplied factors.
    gauge records the factor gauge used to prepare the supplied factors.
    """
    temp_K = validate(temp_K, ge=0, name="temp_K")
    gauge = normalize_gauge(gauge)
    freqs = validate(freqs, ndim=1, name="freqs")
    factors = validate(factors, ndim=3, name="factors")
    weights = validate(weights, ndim=1, name="weights")
    coords = tuple(coords)
    if not coords or len(set(coords)) != len(coords):
        raise ValueError("Coordinates must be nonempty and unique.")
    if not len(freqs) or np.any(np.diff(freqs) <= 0):
        raise ValueError("Frequencies must be strictly increasing.")
    if weights.shape != freqs.shape or np.any(weights <= 0):
        raise ValueError("Quadrature weights must be positive and match the frequencies.")
    if factors.shape != (len(coords), len(coords), len(freqs)):
        raise ValueError("Factors must have shape (coords, coords, freqs).")
    if isinstance(n_coeffs, Mapping):
        if set(n_coeffs) != set(coords):
            raise ValueError("n_coeffs must specify every anchor coordinate exactly once.")
        lengths = dict(n_coeffs)
    else:
        lengths = dict.fromkeys(coords, n_coeffs)
    for coord, length in lengths.items():
        lengths[coord] = validate(length, dtype=int, ge=1, name=f"n_coeffs[{coord}]")

    return tuple(build_column_chain(freqs, factors, weights, coords, col, n_coeffs=lengths[anchor], temp_K=temp_K, gauge=gauge) for col, anchor in enumerate(coords))


def build_column_chain(freqs, factors, weights, coords: Sequence[str], col: int, *, n_coeffs: int, temp_K: float, gauge: str) -> ChainCoeffs:
    """Map factor column 'col', anchored at coords[col], with inputs already validated by build_correlated_chains."""
    anchor = coords[col]
    amplitudes = factors[:, col]
    h = amplitudes[col]
    if np.any(amplitudes[:, h == 0] != 0):
        raise ValueError(f"Anchor {anchor} does not cover the support of its factor column.")
    support = h != 0
    if not np.any(support):
        raise ValueError(f"Coordinate {anchor} has no chain: its SD is zero after windowing or is fully dependent on earlier coordinates in its correlation block. Remove it or reorder the block.")
    if np.any(h < 0):
        raise ValueError("Anchor factors must be nonnegative in the chosen factor gauge.")
    sources = [i for i in range(len(coords)) if i != col and np.any(amplitudes[i] != 0)]
    anchor_weights = np.pi * h[support] ** 2 * weights[support]
    coupled = tuple(np.pi * amplitudes[i, support] * h[support] * weights[support] for i in sources)
    return build_chain(
        freqs[support], anchor_weights, n_coeffs=min(n_coeffs, int(support.sum())),
        anchor=anchor, temp_K=temp_K, gauge=gauge, lrc_coords=tuple(coords[i] for i in sources), coupled_weights_channels=coupled,
    )
