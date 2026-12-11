import re
from math import isclose
from numbers import Integral, Real

import numpy as np

from .constants import GAUGES

LABEL = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def is_label(label) -> bool:
    """Return whether 'label' is a string of letters, digits and underscores starting with a letter."""
    return isinstance(label, str) and LABEL.fullmatch(label) is not None


def validate(value, *, dtype=float, ndim=0, shape=None, gt=None, ge=None, lt=None, le=None, finite=True, copy=True, name="value"):
    """Return a real number or NumPy array after checking its type, dimensions and bounds.

    dtype is float or int; integer conversion must be exact. ndim=0 returns a
    Python scalar. Arrays require explicit ndim, and shape may use None for
    unconstrained axes. Arrays are copied by default; copy=False preserves views
    when their dtype already matches. Strings and booleans are rejected.
    finite=False permits infinity, but NaN is always rejected.
    """
    if dtype is not float and dtype is not int:
        raise TypeError("dtype must be float or int.")
    if type(ndim) is not int or ndim < 0:
        raise ValueError("ndim must be a nonnegative integer.")
    if (gt is not None and ge is not None) or (lt is not None and le is not None):
        raise ValueError("Specify only one of gt/ge and one of lt/le.")
    for bound in (gt, ge, lt, le):
        if bound is not None:
            if isinstance(bound, (bool, np.bool_)) or not isinstance(bound, Real):
                raise TypeError("Bounds must be real numbers.")
            if bound != bound:
                raise ValueError("Bounds must not be NaN.")
    lower, upper = gt if gt is not None else ge, lt if lt is not None else le
    if lower is not None and upper is not None and (lower > upper or (lower == upper and (gt is not None or lt is not None))):
        raise ValueError("Lower and upper bounds describe an empty interval.")
    if shape is not None:
        shape = tuple(shape)
        if len(shape) != ndim or any(size is not None and (type(size) is not int or size < 0) for size in shape):
            raise ValueError("shape must contain ndim nonnegative integers or None entries.")

    raw = np.asarray(value)
    if raw.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional, got {raw.ndim} dimensions.")
    if shape is not None and any(expected is not None and expected != actual for expected, actual in zip(shape, raw.shape)):
        raise ValueError(f"{name} must have shape {shape}, got {raw.shape}.")
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real.")

    if ndim == 0:
        scalar = raw.item()
        if isinstance(scalar, (bool, np.bool_)) or not isinstance(scalar, Real):
            raise TypeError(f"{name} must be a real number; strings and booleans are not accepted.")
        if not isinstance(scalar, Integral) and (np.isnan(scalar) or ((finite or dtype is int) and not np.isfinite(scalar))):
            raise ValueError(f"{name} must be finite.")
        try:
            result = dtype(scalar)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{name} cannot be represented as {dtype.__name__}.") from exc
        if dtype is int and result != scalar:
            raise ValueError(f"{name} must be an integer.")
        if dtype is float and not np.isfinite(result) and (finite or isinstance(scalar, Integral) or np.isfinite(scalar)):
            raise ValueError(f"{name} must be finite.")
    else:
        if raw.dtype.kind not in "iuf" or (isinstance(value, (list, tuple)) and any(isinstance(item, (bool, np.bool_)) for item in np.asarray(value, dtype=object).flat)):
            raise TypeError(f"{name} must contain real numbers; strings and booleans are not accepted.")
        if np.any(np.isnan(raw)) or ((finite or dtype is int) and not np.all(np.isfinite(raw))):
            raise ValueError(f"{name} must contain finite values.")
        if dtype is int:
            if np.any(raw != np.trunc(raw)):
                raise ValueError(f"{name} must contain integers.")
            limits = np.iinfo(int)
            if np.any(raw < limits.min) or np.any(raw >= int(limits.max) + 1):
                raise ValueError(f"{name} contains values outside the integer dtype range.")
        with np.errstate(over="ignore", invalid="ignore"):
            result = np.array(raw, dtype=dtype, copy=True) if copy else np.asarray(raw, dtype=dtype)
        if dtype is float and np.any(np.isfinite(raw) & ~np.isfinite(result)):
            raise ValueError(f"{name} contains values outside the float dtype range.")

    for bound, comparison, symbol in ((gt, np.greater, ">"), (ge, np.greater_equal, ">="), (lt, np.less, "<"), (le, np.less_equal, "<=")):
        if bound is not None and not np.all(comparison(result, bound)):
            raise ValueError(f"{name} must be {symbol} {bound}.")
    return result


def normalize_correlation_blocks(coords, blocks) -> tuple[tuple[str, ...], ...]:
    """Validate coordinates and their partition; no blocks permits all correlations."""
    if not coords or any(not is_label(coord) for coord in coords) or len(set(coords)) != len(coords):
        raise ValueError("Coordinate labels must be nonempty, unique labels of letters, digits and underscores.")
    blocks = tuple(tuple(block) for block in blocks) if blocks is not None else ()
    blocks = blocks or (tuple(coords),)
    if any(not block for block in blocks) or sorted(coord for block in blocks for coord in block) != sorted(coords):
        raise ValueError("Correlation blocks must partition the coordinates into nonempty groups.")
    return blocks


def normalize_gauge(gauge: str, *, allow_legacy: bool = False) -> str:
    """Return a canonical factor-gauge name."""
    normalized = str(gauge).strip().lower()
    if allow_legacy and normalized in ("cholesky_lower", "cholesky_upper"):
        return normalized
    if normalized not in GAUGES:
        raise ValueError(f"gauge must be one of {GAUGES}, got {gauge!r}.")
    return normalized


def validate_sd_samples(freqs: np.ndarray, vals: np.ndarray, *, temp_K: float = 0.0) -> None:
    """Check a spectral-density grid and its raw or thermalized samples."""
    if freqs.ndim != 1 or vals.shape != freqs.shape:
        raise ValueError("frequencies and values must be matching one-dimensional arrays.")
    if np.any(np.diff(freqs) <= 0):
        raise ValueError("frequencies must be strictly increasing.")
    if temp_K == 0:
        if np.any(freqs < 0):
            raise ValueError("Negative frequencies require temp_K > 0; 0 K frequencies must be nonnegative.")
        if len(freqs) and freqs[0] == 0 and vals[0] != 0:
            raise ValueError("J(omega=0) can't be nonzero.")


def normalize_chain_data(anchor, ose_prof, nnc_prof, lrc_profs, lrc_coords):
    """Validate chain coordinates and copy matching finite real coefficient vectors."""
    n = len(ose_prof)
    if n == 0 or len(nnc_prof) != n:
        raise ValueError("ose_prof and nnc_prof must have equal, nonzero lengths.")
    lrc_profs = tuple(lrc_profs)
    for lrc_prof in lrc_profs:
        if len(lrc_prof) != n:
            raise ValueError("Each long-range coupling prof must have one coefficient per chain site.")
    coords = tuple(lrc_coords)
    for coord in (anchor, *coords):
        if not is_label(coord):
            raise ValueError("Anchor and coupled coordinates must contain only letters, digits and underscores.")
    if anchor in coords or len(set(coords)) != len(coords):
        raise ValueError("Coupled coordinates must be unique and exclude the anchor.")
    if len(coords) != len(lrc_profs):
        raise ValueError("Each long-range array needs exactly one coupled coordinate.")
    ose_prof = validate(ose_prof, ndim=1, name="ose_prof")
    nnc_prof = validate(nnc_prof, ndim=1, name="nnc_prof")
    lrc_profs = tuple(validate(lrc_prof, ndim=1, name="lrc_prof") for lrc_prof in lrc_profs)
    return coords, ose_prof, nnc_prof, lrc_profs


def normalize_bath_blocks(chains, correlation_blocks) -> tuple[tuple[str, ...], ...]:
    """Check a bath's temperatures, gauges, anchors and correlation membership."""
    if chains and any(not isclose(chain.temp_K, chains[0].temp_K, rel_tol=1e-10, abs_tol=1e-10) for chain in chains):
        raise ValueError("All bath chains must have the same mapping temperature.")
    if chains and any(chain.gauge != chains[0].gauge for chain in chains):
        raise ValueError("All bath chains must have the same mapping gauge.")
    blocks = tuple(tuple(block) for block in correlation_blocks) if correlation_blocks else ()
    if blocks:
        coords = tuple(coord for block in blocks for coord in block)
        blocks = normalize_correlation_blocks(coords, blocks)
    block_of = {coord: i for i, block in enumerate(blocks) for coord in block}
    if len({chain.anchor for chain in chains}) != len(chains):
        raise ValueError("Chain anchors must be unique.")
    for chain in chains:
        if blocks and not set(chain.sources) <= set(block_of):
            raise ValueError(f"Unknown bath coordinate on chain {chain.anchor}.")
        if blocks and any(block_of[chain.anchor] != block_of[source] for source in chain.lrc_coords):
            raise ValueError(f"Chain {chain.anchor} crosses correlation blocks.")
    return blocks


def normalize_freq_windows(windows) -> dict[str, tuple[float | None, float | None]]:
    """Validate coordinate windows, retaining None for unbounded endpoints."""
    if not isinstance(windows, dict):
        raise TypeError("Frequency windows must be a dictionary.")
    normalized = {}
    for coord, bounds in windows.items():
        if len(bounds) != 2:
            raise ValueError(f"Frequency window for {coord or 'all coordinates'} must be a (min, max) pair.")
        normalized[coord] = tuple(None if bound is None else validate(bound, finite=False, name=f"Frequency window for {coord} bound") for bound in bounds)
    for coord, (low, high) in normalized.items():
        low = -np.inf if low is None else low
        high = np.inf if high is None else high
        if not low < high:
            raise ValueError(f"Frequency window for {coord or 'all coordinates'} must satisfy min < max.")
    return normalized
