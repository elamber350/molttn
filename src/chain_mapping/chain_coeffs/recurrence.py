import math

import numpy as np
from numba import njit

from ..shared.validation import normalize_gauge
from .coefficients import ChainCoeffs


def eigvals_to_jacobi(eigvals: np.ndarray, weights: np.ndarray, *, n_coeffs) -> tuple[np.ndarray, np.ndarray]:
    """Return the leading n_coeffs x n_coeffs block of the Jacobi matrix with the given eigenvalues and weights.

    Equivalently, these are the recurrence coefficients of the polynomials orthogonal on the discrete measure.
    Uses the Rutishauser-Kahan-Pal-Walker algorithm: Numer. Math. 44 (1984), 317-335, doi:10.1007/bf01405565 (page 328).
    Truncating each sweep at n_coeffs rows costs O(n_eigvals * n_coeffs) instead of O(n_eigvals^2).

    Returns the diagonal (length n_coeffs) and off-diagonal (length n_coeffs - 1).
    Entries beyond the number of nonzero weights are zero.
    """
    # The algorithm is seeded with the first weight, so drop zero weights.
    nonzero = weights != 0.0
    eigvals, weights = eigvals[nonzero], weights[nonzero]

    diag = np.zeros(n_coeffs)
    # betas[0] accumulates the total weight; betas[k] is the squared off-diagonal element between rows k-1 and k.
    betas = np.zeros(n_coeffs)
    if len(eigvals):
        n = min(n_coeffs, len(eigvals))
        diag[:n] = eigvals[:n]
        betas[0] = weights[0]
        _add_eigvals(eigvals, weights, diag, betas)
    return diag, np.sqrt(betas[1:])


@njit(cache=True)
def _add_eigvals(eigvals, weights, diag, betas):
    """Add eigvals[1:] to the Jacobi matrix one at a time, updating only its leading len(diag) rows in place."""
    for i in range(1, len(eigvals)):
        eigval = eigvals[i]
        weight = weights[i]
        gamma, sigma, tau = 1.0, 0.0, 0.0
        for k in range(min(i + 1, len(diag))):
            rho = betas[k] + weight
            new_beta = gamma * rho
            prev_sigma = sigma
            if rho <= 0.0:
                gamma, sigma = 1.0, 0.0
            else:
                gamma, sigma = betas[k] / rho, weight / rho
            new_tau = sigma * (diag[k] - eigval) - gamma * tau
            diag[k] -= new_tau - tau
            tau = new_tau
            weight = prev_sigma * betas[k] if sigma <= 0.0 else tau * tau / sigma
            betas[k] = new_beta


def _lrc_profs(freqs, weights, ose_prof, offdiag, coupled_weights) -> tuple[np.ndarray, np.ndarray]:
    """Project each coupled measure onto the orthonormal polynomials q_k of the anchor measure.

    Row c of the returned profiles is <coupled_weights[c], q_k> / sqrt(pi) for k = 0 .. n_coeffs - 1.
    Also returns |<q_k, q_{k+1}>_weights|, which measures the loss of orthogonality.
    Each q_k is the monic polynomial rescaled by its computed norm, which avoids overflow and underflow.
    Rescaling the monic recurrence is more accurate than the orthonormal recurrence with offdiag as coefficients.
    """
    n_coeffs = len(ose_prof)
    q_prev = np.zeros_like(freqs)
    q = np.full_like(freqs, 1.0 / math.sqrt(weights.sum()))
    profs = np.zeros((len(coupled_weights), n_coeffs))
    profs[:, 0] = np.einsum("cf,f->c", coupled_weights, q)
    overlaps = np.zeros(n_coeffs - 1)
    norm = 1.0
    for k in range(n_coeffs - 1):
        # norm is the ratio of the previous two monic norms, so offdiag[k - 1]**2 / norm rescales the monic beta_k.
        q_next = (freqs - ose_prof[k]) * q - (offdiag[k - 1] ** 2 / norm if k else 0.0) * q_prev
        norm = math.sqrt(np.einsum("f,f,f->", weights, q_next, q_next))
        q_next /= norm
        overlaps[k] = abs(np.einsum("f,f,f->", weights, q, q_next))
        profs[:, k + 1] = np.einsum("cf,f->c", coupled_weights, q_next)
        q_prev, q = q, q_next
    return profs / math.sqrt(math.pi), overlaps


def build_chain(freqs: np.ndarray, weights: np.ndarray, *, n_coeffs, anchor: str, temp_K: float, gauge: str = "cholesky", lrc_coords=(), coupled_weights_channels=()) -> ChainCoeffs:
    """Build a labeled bath chain with zero or more long-range couplings (LRCs).

    Args:
        freqs (sequence of float): Quadrature frequencies in Hartree.
        weights (sequence of float): Anchor measure weights at each frequency.
        n_coeffs (int): Number of chain sites; at most the number of nonzero weights.
        anchor (str): Anchor collective coordinate.
        temp_K: Temperature in Kelvin used to prepare the supplied measure.
        gauge (str): Factor gauge used to prepare the supplied measures.
        lrc_coords: One coordinate label per LRC.
        coupled_weights_channels: One cross-correlated weight array per LRC.

    Returns:
        ChainCoeffs with coefficients and adjacent-polynomial overlap diagnostics.
    """
    gauge = normalize_gauge(gauge)
    if n_coeffs > np.count_nonzero(weights):
        raise ValueError(f"n_coeffs ({n_coeffs}) exceeds the number of nonzero weights ({np.count_nonzero(weights)}).")
    coupled_weights = np.asarray(coupled_weights_channels, dtype=np.float64).reshape(-1, len(freqs))

    ose_prof, offdiag = eigvals_to_jacobi(freqs, weights, n_coeffs=n_coeffs)
    nnc_prof = np.concatenate(([math.sqrt(weights.sum() / math.pi)], offdiag))
    lrc_profs, overlaps = _lrc_profs(freqs, weights, ose_prof, offdiag, coupled_weights)
    if n_coeffs > 1:
        k = int(np.argmax(overlaps))
        print(f"{anchor}: max adjacent-polynomial overlap = {overlaps[k]:.3e} (degrees {k}, {k + 1})")
    return ChainCoeffs(anchor=anchor, temp_K=temp_K, gauge=gauge, lrc_coords=lrc_coords, ose_prof=ose_prof, nnc_prof=nnc_prof, lrc_profs=tuple(lrc_profs), adj_poly_overlaps=overlaps)
