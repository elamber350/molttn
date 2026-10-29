from collections.abc import Mapping
from dataclasses import dataclass, fields

import numpy as np

from treetn import validate
from treetn.backend import array_module, to_numpy
from treetn.networks import TreeTNO

from .results import AIEResumeData

# Per site: (virtual index of the electronic block, static block, lowering dipole operator).
PulseBlocks = Mapping[str, tuple[tuple[int, ...], np.ndarray, np.ndarray]]


@dataclass(frozen=True, kw_only=True)
class GaussianPulse:
    """E(t) = amplitude * exp(-4 * ln(2) * ((t - center) / fwhm)**2) * cos(omega * (t - center))."""

    amplitude: float
    omega: float
    center: float
    fwhm: float

    def __post_init__(self) -> None:
        for name, bounds in (("amplitude", {}), ("omega", {"ge": 0}), ("center", {}), ("fwhm", {"gt": 0})):
            object.__setattr__(self, name, validate(getattr(self, name), name=name, **bounds))

    def envelope(self, t: float | np.ndarray) -> float | np.ndarray:
        """Evaluate the signed field envelope at scalar or array times."""
        offset = np.asarray(t, dtype=float) - self.center
        result = self.amplitude * np.exp(-4.0 * np.log(2.0) * (offset / self.fwhm) ** 2)
        return float(result) if result.ndim == 0 else result

    def __call__(self, t: float | np.ndarray) -> float | np.ndarray:
        return self.envelope(t) * np.cos(self.omega * (np.asarray(t, dtype=float) - self.center))


def pulse_metadata(pulse: GaussianPulse | None, *, active: bool) -> dict:
    if pulse is None:
        return {}
    return {"pulse_type": "gaussian_cosine", "driving_enabled": active, **{f"pulse_{item.name}": getattr(pulse, item.name) for item in fields(pulse)}}


def resolve_pulse(pulse: GaussianPulse | None, resume: AIEResumeData | None) -> GaussianPulse | None:
    """Recover saved parameters and reject changes to a resumed experiment."""
    if pulse is not None and not isinstance(pulse, GaussianPulse):
        raise TypeError("pulse must be a GaussianPulse or None.")
    if resume is None:
        return pulse
    metadata = resume.metadata
    stored = None
    if "pulse_type" in metadata:
        if metadata["pulse_type"] != "gaussian_cosine":
            raise ValueError("Unsupported saved pulse type.")
        try:
            stored = GaussianPulse(**{item.name: metadata[f"pulse_{item.name}"] for item in fields(GaussianPulse)})
        except KeyError as exc:
            raise ValueError("Resume metadata is missing pulse parameters.") from exc
    if pulse is not None and pulse != stored:
        raise ValueError("Pulse parameters differ from the checkpoint; omit pulse to recover the saved pulse.")
    return stored


def make_pulse_hooks(pulse: GaussianPulse | None, *, energy_ref: float, blocks: PulseBlocks, resume: AIEResumeData | None = None):
    """Build time-dependent update and static restoration callbacks from 'blocks'."""
    if pulse is None:
        return None, None

    def block_at_time(static, lowering, time, xp):
        phase = xp.exp(-1j * energy_ref * time)
        lowering = xp.asarray(lowering)
        return xp.asarray(static) + pulse(time) * (phase * lowering + phase.conj() * lowering.conj().T)

    def update(tno: TreeTNO, time: float) -> None:
        for site, (idx, static, lowering) in blocks.items():
            tensor = tno.site_tensors[site]
            tensor[idx] = block_at_time(static, lowering, time, array_module(tensor))

    def restore_static_ham(tno: TreeTNO) -> None:
        for site, (idx, static, _) in blocks.items():
            tensor = tno.site_tensors[site]
            tensor[idx] = array_module(tensor).asarray(static)

    if resume is not None:
        active = resume.metadata.get("run_mode") == "absorption"
        for site, (idx, static, lowering) in blocks.items():
            expected = block_at_time(static, lowering, resume.final_time, np) if active else static
            stored = to_numpy(resume.evolution.tno.site_tensors[site][idx])
            if stored.shape != expected.shape or not np.allclose(stored, expected, rtol=1e-12, atol=1e-14):
                raise ValueError(f"Resume electronic Hamiltonian at {site!r} differs from the configuration and saved pulse.")
    return update, restore_static_ham


__all__ = ["GaussianPulse", "PulseBlocks", "make_pulse_hooks", "pulse_metadata", "resolve_pulse"]
