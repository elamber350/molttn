from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .._validation import validate


def resolve_evolve_times(evolve_times: Sequence[float], *, label: str = "evolve_times") -> tuple[float, ...]:
    """Validate and normalize an evolution grid."""
    if evolve_times is None:
        raise ValueError(f"{label} must be a non-empty one-dimensional sequence of finite times.")
    try:
        vals = validate(evolve_times, ndim=1, copy=False, name=label)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a non-empty one-dimensional sequence of finite times.") from exc
    if vals.size == 0:
        raise ValueError(f"{label} must be a non-empty one-dimensional sequence of finite times.")
    if vals[0] < 0.0 or np.any(np.diff(vals) <= 0.0):
        raise ValueError(f"{label} must contain nonnegative, strictly increasing times.")
    return tuple(float(val) for val in vals)


def resolve_step_times(requested_times: Sequence[float] | None, *, evolve_times: Sequence[float], label: str) -> tuple[float, ...]:
    """Validate post-step action times and return their canonical grid values."""
    if requested_times is None:
        return ()
    try:
        vals = validate(requested_times, ndim=1, copy=False, name=label)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a one-dimensional sequence of finite times.") from exc

    grid = np.asarray(evolve_times, dtype=np.float64)
    matched_idxs: set[int] = set()
    for val in vals:
        matches = np.flatnonzero(np.isclose(grid, val, rtol=1e-12, atol=1e-12))
        if matches.size == 0 or matches[0] == 0:
            raise ValueError(f"{label} must contain post-step times from evolve_times.")
        matched_idxs.add(int(matches[0]))
    return tuple(float(grid[idx]) for idx in sorted(matched_idxs))
