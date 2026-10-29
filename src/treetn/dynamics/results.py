from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..networks import TreeTNO, TreeTNS
from .schmidt import _stack_padded


@dataclass
class EvolutionRun:
    latest_tns: TreeTNS
    tno: TreeTNO
    times: np.ndarray
    measurements_by_label: dict[str, np.ndarray]
    schmidt_hist: tuple[np.ndarray, dict[str, np.ndarray]] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def concatenate_evolution_runs(prev: EvolutionRun, continuation: EvolutionRun) -> EvolutionRun:
    """Join two evolution runs that share one boundary time."""
    prev_times = np.asarray(prev.times, dtype=np.float64)
    continuation_times = np.asarray(continuation.times, dtype=np.float64)
    if prev_times.ndim != 1 or prev_times.size == 0:
        raise ValueError("Previous evolution times must be a non-empty 1D array.")
    if continuation_times.ndim != 1 or continuation_times.size == 0:
        raise ValueError("Continuation evolution times must be a non-empty 1D array.")
    if not np.isclose(prev_times[-1], continuation_times[0], rtol=1e-12, atol=1e-12):
        raise ValueError(f"Evolution runs must share a boundary time: previous ends at {prev_times[-1]:g}, continuation starts at {continuation_times[0]:g}.")

    def vals_or_nan(run: EvolutionRun, other: EvolutionRun, label: str) -> np.ndarray:
        """A label recorded by only one run is NaN over the other run's times."""
        if label in run.measurements_by_label:
            return np.asarray(run.measurements_by_label[label])
        template = np.asarray(other.measurements_by_label[label])
        return np.full((np.size(run.times), *template.shape[1:]), np.nan, dtype=np.result_type(template.dtype, np.float64))

    measurements: dict[str, np.ndarray] = {}
    for label in sorted({*prev.measurements_by_label, *continuation.measurements_by_label}):
        prev_vals, continuation_vals = vals_or_nan(prev, continuation, label), vals_or_nan(continuation, prev, label)
        if prev_vals.shape[1:] != continuation_vals.shape[1:]:
            raise ValueError(f"Cannot concatenate measurement {label!r}: previous shape {prev_vals.shape} does not match continuation shape {continuation_vals.shape}.")
        measurements[label] = np.concatenate([prev_vals, continuation_vals[1:]], axis=0)

    prev_schmidt_times, prev_schmidt_coeffs = prev.schmidt_hist or (np.asarray([], dtype=np.float64), {})
    continuation_schmidt_times, continuation_schmidt_coeffs = continuation.schmidt_hist or (np.asarray([], dtype=np.float64), {})
    prev_schmidt_times = np.asarray(prev_schmidt_times, dtype=np.float64)
    continuation_schmidt_times = np.asarray(continuation_schmidt_times, dtype=np.float64)
    drop_continuation_schmidt = int(
        prev_schmidt_times.size > 0 and continuation_schmidt_times.size > 0 and np.isclose(prev_schmidt_times[-1], continuation_schmidt_times[0], rtol=1e-12, atol=1e-12)
    )
    schmidt_coeffs: dict[str, np.ndarray] = {}
    for site in sorted(set(prev_schmidt_coeffs) | set(continuation_schmidt_coeffs)):
        if site not in prev_schmidt_coeffs:
            schmidt_coeffs[site] = np.asarray(continuation_schmidt_coeffs[site])[drop_continuation_schmidt:]
        elif site not in continuation_schmidt_coeffs:
            schmidt_coeffs[site] = np.asarray(prev_schmidt_coeffs[site])
        else:
            schmidt_coeffs[site] = _stack_padded([*np.asarray(prev_schmidt_coeffs[site]), *np.asarray(continuation_schmidt_coeffs[site])[drop_continuation_schmidt:]])

    schmidt_times = np.concatenate([prev_schmidt_times, continuation_schmidt_times[drop_continuation_schmidt:]])
    return EvolutionRun(
        latest_tns=continuation.latest_tns,
        tno=continuation.tno,
        times=np.concatenate([prev_times, continuation_times[1:]]),
        measurements_by_label=measurements,
        schmidt_hist=(schmidt_times, schmidt_coeffs) if schmidt_times.size else None,
        metadata={**prev.metadata, **continuation.metadata},
    )
