import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

import numpy as np

from ..shared.constants import HARTREE_TO_CM1, KB_HARTREE_PER_K, SD_MATRIX_RTOL
from ..shared.validation import is_label, validate, validate_sd_samples


@dataclass(frozen=True)
class SD:
    """One (thermalized, see Tamascelli et al., Phys. Rev. Lett. 123, 090402 (2019)) spectral density specified by frequencies, values, and temperature.
    
    Unthermalized SDs must vanish at f=0.
    """

    freqs: np.ndarray
    vals: np.ndarray
    temp_K: float = 0.0
    spec: Mapping | None = field(default=None, kw_only=True, repr=False, compare=False)

    def __post_init__(self):
        freqs = validate(self.freqs, ndim=1, name="freqs")
        vals = validate(self.vals, ndim=1, name="vals")
        temp_K = validate(self.temp_K, ge=0, name="temp_K")
        validate_sd_samples(freqs, vals, temp_K=temp_K)
        freqs.flags.writeable = False
        vals.flags.writeable = False
        object.__setattr__(self, "temp_K", temp_K)
        object.__setattr__(self, "freqs", freqs)
        object.__setattr__(self, "vals", vals)
        if self.spec is not None:
            object.__setattr__(self, "spec", MappingProxyType(dict(self.spec)))

    @classmethod
    def from_spec(cls, freqs, *, shape: str, cutoff_cm1: float, huang_rhys: float, sigma_cm1: float | None = None) -> "SD":
        """Sample a Debye, exponential-Ohmic, or Gaussian lineshape.

        huang_rhys is dimensionless: reorganization energy / cutoff.
        With c = cutoff and lambda = huang_rhys * c (all frequencies in Hartree):
        - Debye: 2 * lambda * c * omega / (omega**2 + c**2).
        - Ohmic: pi * lambda / c * omega * exp(-omega / c).
        - Gaussian: pi * lambda / N * omega * exp(-0.5 * ((omega - c) / sigma)**2), N = sigma * sqrt(pi / 2) * (1 + erf(c / (sqrt(2) * sigma))).
        All shapes satisfy integral_0^inf J(omega) / (pi * omega) domega = huang_rhys * cutoff, with cutoff converted to Hartree.
        Gaussian requires positive sigma_cm1 (standard deviation in cm^-1) and uses omega * exp(-0.5 * ((omega - cutoff) / sigma)**2), normalized over positive frequencies.
        Other shapes don't accept sigma_cm1.
        """
        if shape not in ("debye", "ohmic", "gaussian"):
            raise ValueError(f"unsupported added SD shape: {shape}")
        omega = validate(freqs, ndim=1, copy=False, name="freqs")
        cutoff_cm1 = validate(cutoff_cm1, gt=0, name="added SD cutoff_cm1")
        huang_rhys = validate(huang_rhys, ge=0.0, name="added SD huang_rhys")
        cutoff = cutoff_cm1 / HARTREE_TO_CM1
        reorg_energy = huang_rhys * cutoff
        if shape != "gaussian" and sigma_cm1 is not None:
            raise ValueError("sigma_cm1 is only supported for gaussian")
        spec = dict(shape=shape, cutoff_cm1=cutoff_cm1, huang_rhys=huang_rhys)
        if shape == "debye":
            vals = 2.0 * reorg_energy * cutoff * omega / (omega * omega + cutoff * cutoff)
        elif shape == "ohmic":
            vals = np.pi * reorg_energy / cutoff * omega * np.exp(-omega / cutoff)
        else:
            sigma_cm1 = validate(sigma_cm1, gt=0, name="added SD sigma_cm1")
            sigma = sigma_cm1 / HARTREE_TO_CM1
            normalization = sigma * np.sqrt(np.pi / 2.0) * (1.0 + math.erf(cutoff / (np.sqrt(2.0) * sigma)))
            vals = np.pi * reorg_energy / normalization * omega * np.exp(-0.5 * ((omega - cutoff) / sigma)**2)
            spec["sigma_cm1"] = sigma_cm1
        return cls(omega, vals, spec=spec)

    def window(self, *, lower_cm1=None, upper_cm1=None) -> "SD":
        """Return a copy cropped to inclusive cm^-1 bounds; None is unbounded."""
        low = -np.inf if lower_cm1 is None else float(lower_cm1) / HARTREE_TO_CM1
        high = np.inf if upper_cm1 is None else float(upper_cm1) / HARTREE_TO_CM1
        if not low < high:
            raise ValueError("Frequency bounds must satisfy lower < upper.")
        keep = (self.freqs >= low) & (self.freqs <= high)
        return replace(self, freqs=self.freqs[keep], vals=self.vals[keep])

    def band_center_cm1(self) -> float:
        """Return the midpoint of nonzero support in cm^-1; zero if empty."""
        support = self.freqs[self.vals != 0]
        return float((support[0] + support[-1]) * HARTREE_TO_CM1 / 2) if support.size else 0.0

    def quarter_bandwidth_cm1(self) -> float:
        """Return one quarter of the nonzero support span in cm^-1; zero if empty."""
        support = self.freqs[self.vals != 0]
        return float((support[-1] - support[0]) * HARTREE_TO_CM1 / 4) if support.size else 0.0

    def reorg_energy_cm1(self, *, lower_cm1=None, upper_cm1=None) -> float:
        """Compute integral J(omega)/(pi * omega) in cm^-1 over their support.

        Thermalized SDs include negative frequencies and use abs(omega).
        Optional integration bounds are in cm^-1; zero-frequency points are excluded.
        Return NaN if fewer than two nonzero-frequency samples remain.
        """
        low = -np.inf if lower_cm1 is None else float(lower_cm1) / HARTREE_TO_CM1
        high = np.inf if upper_cm1 is None else float(upper_cm1) / HARTREE_TO_CM1
        keep = (self.freqs != 0.0) & (self.freqs >= low) & (self.freqs <= high)
        omega = self.freqs[keep]
        if omega.size < 2:
            return float("nan")
        reorg = np.trapezoid(self.vals[keep] / (np.pi * np.abs(omega)), omega)
        return float(reorg * HARTREE_TO_CM1)


@dataclass(frozen=True)
class SDMatrix:
    """Unthermalized matrix of SDs on shared frequency grid.

    'vals' has shape (coord, coord, frequency), and must be real, symmetric and positive semidefinite at each frequency (zero matrix at zero frequency).
    'coords' gives the order of both matrix axes.

    Supply both cross entries explicitly; use zeros for absent correlations.
    Input arrays are copied and stored in frequency-last order.
    Matrix and SD arrays are read-only copies; use add() to update a coord and its cross SDs together.
    """

    freqs: np.ndarray
    vals: np.ndarray
    coords: tuple[str, ...]
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        coords = tuple(self.coords)
        if not coords or any(not is_label(coord) for coord in coords) or len(set(coords)) != len(coords):
            raise ValueError("coords must be nonempty, unique labels of letters, digits and underscores starting with a letter.")
        freqs = validate(self.freqs, ndim=1, name="freqs")
        if not len(freqs):
            raise ValueError("SDMatrix frequencies must be nonempty.")
        sd_matrix = validate(self.vals, ndim=3, shape=(len(coords), len(coords), len(freqs)), name="vals")
        for sd in sd_matrix.reshape(-1, len(freqs)):
            validate_sd_samples(freqs, sd)

        tol = SD_MATRIX_RTOL * np.max(np.abs(sd_matrix), axis=(0, 1))

        mismatch = np.abs(sd_matrix - sd_matrix.swapaxes(0, 1))
        asymmetric = np.max(mismatch, axis=(0, 1)) > tol
        if np.any(asymmetric):
            f = np.flatnonzero(asymmetric)[0]
            i, j = np.unravel_index(np.argmax(mismatch[:, :, f]), mismatch.shape[:2])
            raise ValueError(f"sd matrix must be symmetric: coords {coords[i]!r} and {coords[j]!r} at freq idx {f} ({freqs[f]:.6g}) have mismatch")
        min_eigvals = np.linalg.eigvalsh(np.moveaxis(sd_matrix, -1, 0))[:, 0]
        non_psd = min_eigvals < -tol
        if np.any(non_psd):
            f = np.flatnonzero(non_psd)[0]
            raise ValueError(f"sd matrix must be positive semidefinite: freq idx {f} ({freqs[f]:.6g}), smallest eigval {min_eigvals[f]:.6g} below the allowed min {-tol[f]:.6g}")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a JSON object")
        json.dumps(self.metadata, allow_nan=False)
        freqs.flags.writeable = False
        sd_matrix.flags.writeable = False
        object.__setattr__(self, "freqs", freqs)
        object.__setattr__(self, "coords", coords)
        object.__setattr__(self, "vals", sd_matrix)

    def in_order(self, coords):
        """Reorder both matrix axes by coordinates; require the complete coord set."""
        coords = tuple(coords)
        if len(coords) != len(self.coords) or set(coords) != set(self.coords):
            raise ValueError(f"Expected coords {coords}, got {self.coords}")
        if coords == self.coords:
            return self
        order = [self.coords.index(coord) for coord in coords]
        return replace(self, coords=coords, vals=self.vals[order][:, order])

    def add(self, coord: str, sd: SD, *, renormalize_cross_sds: bool = True) -> "SDMatrix":
        """Add a nonnegative, zero-temperature SD on the matrix's frequency grid.

        By default, preserve pair correlations by rescaling affected cross SDs.
        Set renormalize_cross_sds=False to leave cross SDs unchanged.
        Pairs with a zero diagonal retain a zero cross SD.
        Inputs are unchanged; metadata records modded coords and ordered history of lineshape parameters.
        """
        if not isinstance(renormalize_cross_sds, bool):
            raise ValueError("renormalize_cross_sds must be a boolean.")
        if not isinstance(coord, str) or coord not in self.coords:
            raise ValueError(f"Unknown added SD coord {coord!r}.")
        if not isinstance(sd, SD):
            raise TypeError("Added lineshape must be an SD.")
        if sd.temp_K > 0:
            raise ValueError("Added lineshape must have temp_K=0.")
        if not np.array_equal(sd.freqs, self.freqs):
            raise ValueError("Added lineshape must use the same frequency grid as the SDMatrix.")
        if np.any(sd.vals < 0.0):
            raise ValueError("Added lineshape must be nonnegative.")
        sd_matrix = self.vals
        old = np.einsum("iif->if", sd_matrix)
        new = old.copy()
        i = self.coords.index(coord)
        new[i] = sd_matrix[i, i] + sd.vals
        if renormalize_cross_sds:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(old > 0.0, np.sqrt(new / old), 0.0)
            modded = sd_matrix * ratio[:, None, :] * ratio[None, :, :]
        else:
            modded = sd_matrix.copy()
        idx = np.arange(len(self.coords))
        modded[idx, idx] = new
        addition = dict(coord=coord, **(sd.spec if sd.spec is not None else {"shape": "sampled"}))
        if not renormalize_cross_sds:
            addition["renormalize_cross_sds"] = False
        metadata = {**self.metadata, "modded_coords": sorted(set(self.metadata.get("modded_coords", ())) | {coord}), "added_sds": [*self.metadata.get("added_sds", ()), addition]}
        return SDMatrix(self.freqs, modded, self.coords, metadata=metadata)


def bose_occupation(freqs, temp_K: float) -> np.ndarray:
    """( exp(beta * omega) - 1)^-1"""
    freqs = np.asarray(freqs, dtype=np.float64)
    if temp_K == 0:
        return np.zeros_like(freqs)
    exponent = freqs / (KB_HARTREE_PER_K * temp_K)
    return np.exp(-exponent) / (-np.expm1(-exponent))


def therm_freqs(freqs, temp_K: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return thermal frequencies, their source indices and thermal factors.

    'freqs' are nonnegative and increasing; the spectral density is zero at zero frequency.
    Following Tamascelli, Phys. Rev. Lett. 123, 090402 (2019), frequency -w carries J(w) n(w) and frequency w carries J(w) (1 + n(w)).
    Only positive frequencies exist at 0 K.
    At finite temperature the zero-frequency point carries the mean of its neighbours, J(w1) (1 + 2 n(w1)) / 2, which tends to kT J'(0) as w1 -> 0.
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    source_indices = np.flatnonzero(freqs > 0)
    positive_freqs = freqs[source_indices]
    if temp_K == 0:
        return positive_freqs, source_indices, np.ones_like(positive_freqs)
    occ = bose_occupation(positive_freqs, temp_K)
    # No zero-frequency
    if len(source_indices) == len(freqs):
        return np.concatenate((-positive_freqs[::-1], positive_freqs)), np.concatenate((source_indices[::-1], source_indices)), np.concatenate((occ[::-1], 1.0 + occ))
    if not len(source_indices):
        raise ValueError("A zero frequency needs a positive neighbour at finite temperature.")
    # Zero-frequency supplied
    return (
        np.concatenate((-positive_freqs[::-1], [0.0], positive_freqs)),
        np.concatenate((source_indices[::-1], [source_indices[0]], source_indices)),
        np.concatenate((occ[::-1], [0.5 + occ[0]], 1.0 + occ)),
    )
