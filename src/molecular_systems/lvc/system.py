import re
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from chain_mapping.shared import is_label, validate

_STATE_LABEL = re.compile(r"[A-Za-z][A-Za-z0-9]*")
_RESERVED_STATES = {"S0", "id", "ham"}


@dataclass(frozen=True, kw_only=True)
class ElectronicSystem:
    """Ground state S0 and excited 'states' with electronic parameters in atomic units.

    Energies and dipoles follow 'states' and 'couplings' follows 'coupling_pairs'.
    State names start with a letter and contain only letters and digits (S0, id and ham are reserved).
    The 'coords' property returns '<state>' for every state, then '<a>_<b>' for each distinct excited-state pair, in state order (01, 02, ..., 12, ...).
    Each coordinate labels the electronic operator that bath chains anchored there couple to.
    energy_ref=None selects the mean excitation energy as the rotating-frame reference.
    """

    name: str
    states: tuple[str, ...]
    energies: tuple[float, ...]
    couplings: tuple[float, ...]
    dipoles: tuple[float, ...]
    energy_ref: float | None = None

    def __post_init__(self) -> None:
        states = tuple(self.states)
        if not is_label(self.name):
            raise ValueError("The system name must start with a letter and contain only letters, digits and underscores.")
        if not states or any(not isinstance(label, str) or _STATE_LABEL.fullmatch(label) is None or label in _RESERVED_STATES for label in states) or len(set(states)) != len(states):
            raise ValueError("State names must be unique, start with a letter, contain only letters and digits (no underscores) and not be S0, id or ham.")
        object.__setattr__(self, "states", states)
        for name, length in (("energies", len(states)), ("couplings", len(self.coupling_pairs)), ("dipoles", len(states))):
            vals = validate(getattr(self, name), ndim=1, name=name)
            if vals.shape != (length,):
                raise ValueError(f"{name} must contain {length} entries.")
            object.__setattr__(self, name, tuple(float(entry) for entry in vals))
        if self.energy_ref is not None:
            object.__setattr__(self, "energy_ref", validate(self.energy_ref, name="energy_ref"))

    @property
    def coupling_pairs(self) -> tuple[tuple[int, int], ...]:
        return tuple(combinations(range(len(self.states)), 2))

    @property
    def coords(self) -> tuple[str, ...]:
        return self.states + tuple(f"{self.states[i]}_{self.states[j]}" for i, j in self.coupling_pairs)

    @property
    def population_labels(self) -> tuple[str, ...]:
        return ("S0", *self.states)

    @property
    def frame_energy(self) -> float:
        return float(np.mean(self.energies)) if self.energy_ref is None else self.energy_ref

    def run_metadata(self) -> dict:
        return {"model": self.name, "energies": self.energies, "couplings": self.couplings, "dipoles": self.dipoles, "energy_ref": self.energy_ref}
