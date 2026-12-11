import contextlib
import io
from collections.abc import Mapping
from functools import cache
from itertools import permutations

import numpy as np

from chain_mapping.chain_coeffs.correlated import build_column_chain, factor_sd_matrix
from chain_mapping.chain_coeffs.workflow import BathConfig, windowed_therm_sds
from chain_mapping.shared.validation import normalize_correlation_blocks, validate
from chain_mapping.spectral_densities.core import SDMatrix

from .adaptive import coupling_totals, lrc_prof_len


def best_cholesky_blocks(
    sd_mat: SDMatrix, config: BathConfig, *, correlation_blocks: tuple[tuple[str, ...], ...] | None, lrc_tail_tol: float | None, init_len: int,
    chain_max_len_by_coord: Mapping[str, int] | None = None,
) -> tuple[tuple[str, ...], ...]:
    """Find the Cholesky block orders that minimize the initial chain TNO cost.

    Cost is the sum of each active chain length times its TNO bond dimension.
    The default search uses the continuum coupling totals and a dynamic program over subsets.
    With explicit chain caps, the coupling totals depend on the order, so score each
    permutation with its retained coefficients. Like TTNConfig, '*' is the fallback cap.
    """
    if config.gauge != "cholesky":
        raise ValueError("Block order sets the factor only in the cholesky gauge.")
    init_len = validate(init_len, dtype=int, ge=1, name="init_len")
    if lrc_tail_tol is not None:
        lrc_tail_tol = validate(lrc_tail_tol, ge=0, le=1, name="lrc_tail_tol")
    blocks = normalize_correlation_blocks(sd_mat.coords, correlation_blocks)
    freqs, weights, _, sds = windowed_therm_sds(sd_mat, config, blocks)
    continuum_totals = dict(zip(sd_mat.coords, np.einsum("iif,f->i", sds, weights) / np.pi, strict=True))
    caps = chain_max_len_by_coord or {}
    if unknown := set(caps) - set(sd_mat.coords) - {"*"}:
        raise ValueError(f"Unknown coordinates in chain_max_len_by_coord: {sorted(unknown)}.")
    lengths = {}
    for coord in sd_mat.coords:
        n_coeffs = config.n_coeffs[coord] if isinstance(config.n_coeffs, Mapping) else config.n_coeffs
        lengths[coord] = min(n_coeffs, validate(caps.get(coord, caps.get("*", n_coeffs)), dtype=int, ge=1, name=f"chain cap for {coord}"))
    index = {coord: i for i, coord in enumerate(sd_mat.coords)}
    best_blocks = []
    for block in blocks:
        n = len(block)
        idx = [index[coord] for coord in block]
        block_sds = sds[np.ix_(idx, idx)]

        @cache
        def column_chain(a: int, before: tuple[int, ...]):
            order = [*before, a, *(i for i in range(n) if i != a and i not in before)]
            factors = factor_sd_matrix(block_sds[np.ix_(order, order)], gauge=config.gauge, rtol=config.rtol)
            with contextlib.redirect_stdout(io.StringIO()):
                return build_column_chain(freqs, factors, weights, tuple(block[i] for i in order), len(before), n_coeffs=lengths[block[a]], temp_K=config.temp_K, gauge=config.gauge)

        def chain_cost(chain, totals) -> int:
            length = init_len
            if lrc_tail_tol is not None:
                for coord, profile in zip(chain.lrc_coords, chain.lrc_profs, strict=True):
                    length = max(length, lrc_prof_len(profile, totals[coord], lrc_tail_tol))
            return min(length, len(chain.ose_prof)) * (4 + chain.n_lrc_profs)

        capped = lrc_tail_tol is not None and ("*" in caps or any(coord in caps for coord in block))

        def order_cost(order: tuple[int, ...]) -> int:
            chains = tuple(column_chain(a, tuple(sorted(order[:i]))) for i, a in enumerate(order))
            totals = coupling_totals(chains) if capped else continuum_totals
            return sum(chain_cost(chain, totals) for chain in chains)

        if capped:
            total, order = min((order_cost(order), order) for order in permutations(range(n)))
        else:
            # Increasing masks visit each subset after all of its subsets; ties keep the earlier-supplied order.
            best = {0: (0, ())}
            for mask in range(1, 1 << n):
                options = []
                for a in (i for i in range(n) if mask >> i & 1):
                    prev_cost, prev_order = best[mask & ~(1 << a)]
                    chain = column_chain(a, tuple(sorted(prev_order)))
                    options.append((prev_cost + chain_cost(chain, continuum_totals), (*prev_order, a)))
                best[mask] = min(options)
            total, order = best[(1 << n) - 1]
        best_blocks.append(tuple(block[i] for i in order))
        print(f"Cholesky order cost {order_cost(tuple(range(n)))} for {block}, {total} for {best_blocks[-1]}", flush=True)
    return tuple(best_blocks)
