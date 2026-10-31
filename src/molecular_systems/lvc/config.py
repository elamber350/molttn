from dataclasses import dataclass

import numpy as np

from treetn import validate

from .layout import RouterLayout
from .system import ElectronicSystem


def _normalize_fock_dim_prof(prof: tuple[int, ...], name: str) -> tuple[int, ...]:
    if not isinstance(prof, (list, tuple)) or not prof:
        raise ValueError(f"{name} must be a non-empty list/tuple of positive integers.")
    return tuple(validate(dim, dtype=int, ge=1, name=name) for dim in prof)


def _chi_taper(n_bonds: int, *, chi_max: int, chi_min: int, center: float, sharpness: float) -> list[int]:
    if n_bonds == 1:
        return [chi_max]

    f_0 = 1.0 / (1.0 + np.exp(sharpness * (0.0 - center)))
    f_1 = 1.0 / (1.0 + np.exp(sharpness * (1.0 - center)))
    f_0_minus_f_1 = f_0 - f_1

    u_j = np.arange(n_bonds, dtype=float) / (n_bonds - 1)
    if abs(f_0_minus_f_1) <= 1e-14:
        normalized_f = 1.0 - u_j
    else:
        f_u_j = 1.0 / (1.0 + np.exp(sharpness * (u_j - center)))
        normalized_f = (f_u_j - f_1) / f_0_minus_f_1
    chi_j = np.ceil(chi_min + (chi_max - chi_min) * np.clip(normalized_f, 0.0, 1.0)).astype(int)
    chi_j[0], chi_j[-1] = chi_max, chi_min
    return chi_j.tolist()


@dataclass(frozen=True)
class ChiProfile:
    """Bond-dimension profile based on sigmoid tapers. Call dims(n_bonds) for the dimensions."""

    chi_max: int
    chi_min: int
    center: float
    sharpness: float

    def __post_init__(self) -> None:
        chi_max = validate(self.chi_max, dtype=int, ge=1, name="chi_max")
        chi_min = validate(self.chi_min, dtype=int, ge=1, name="chi_min")
        center = validate(self.center, ge=0, le=1, name="center")
        sharpness = validate(self.sharpness, gt=0, name="sharpness")
        if chi_max < chi_min:
            raise ValueError(f"chi_max must be >= chi_min (got {chi_max} < {chi_min}).")
        object.__setattr__(self, "chi_max", chi_max)
        object.__setattr__(self, "chi_min", chi_min)
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "sharpness", sharpness)

    def dims(self, n_bonds: int) -> list[int]:
        return _chi_taper(validate(n_bonds, dtype=int, ge=1, name="n_bonds"), chi_max=self.chi_max, chi_min=self.chi_min, center=self.center, sharpness=self.sharpness)


@dataclass(frozen=True, kw_only=True)
class TTNConfig:
    """Tree layout, bond dimensions, Fock dimensions and maximum chain lengths.

    Every field is required. Chain dictionaries are keyed by the system's coordinates or '*';
    an exact coordinate entry takes precedence over '*'. Fock and bond profs must cover every
    coordinate; each prof repeats its final entry. Unspecified maximum lengths use all coefficients.
    'router_layout=RouterLayout()' attaches every chain to the root. Each router uses its own
    'router_chi_by_router' entry, else its nearest named ancestor's, else '*'; every router must be covered.
    Fock dims are initial dims; ChainGrowth and FockGrowth control adaptive growth.
    Model-dependent checks run during assembly.
    """

    router_layout: RouterLayout
    router_chi_by_router: dict[str, int]
    chain_max_len_by_coord: dict[str, int]
    fock_dim_prof_by_coord: dict[str, tuple[int, ...]]
    chi_prof_by_coord: dict[str, ChiProfile]

    def __post_init__(self) -> None:
        if not isinstance(self.router_layout, RouterLayout):
            raise ValueError("router_layout must be a RouterLayout.")
        if any(not isinstance(t, ChiProfile) for t in self.chi_prof_by_coord.values()):
            raise ValueError("Bond profs must be ChiProfile instances.")
        max_len_by_coord = {key: validate(value, dtype=int, ge=1, name=f"chain_max_len_by_coord[{key}]") for key, value in self.chain_max_len_by_coord.items()}
        profs = {key: _normalize_fock_dim_prof(prof, f"fock_dim_prof_by_coord[{key}]") for key, prof in self.fock_dim_prof_by_coord.items()}
        router_dims = {key: validate(value, dtype=int, ge=1, name=f"router_chi_by_router[{key}]") for key, value in self.router_chi_by_router.items()}
        for name, vals in (
            ("chain_max_len_by_coord", max_len_by_coord),
            ("fock_dim_prof_by_coord", profs),
            ("router_chi_by_router", router_dims),
            ("chi_prof_by_coord", dict(self.chi_prof_by_coord)),
        ):
            object.__setattr__(self, name, vals)

    def validate(self, system: ElectronicSystem) -> None:
        """Check system-dependent router names, dimensions and coordinates."""
        for name in ("chain_max_len_by_coord", "fock_dim_prof_by_coord", "chi_prof_by_coord"):
            extra = set(getattr(self, name)) - set(system.coords) - {"*"}
            if extra:
                raise ValueError(f"Unknown coordinates in {name}: {sorted(extra)}.")
        for name in ("fock_dim_prof_by_coord", "chi_prof_by_coord"):
            missing = [] if "*" in getattr(self, name) else [coord for coord in system.coords if coord not in getattr(self, name)]
            if missing:
                raise ValueError(f"{name} must set '*' or cover these coordinates: {missing}.")
        extra = set(self.router_layout.router_of_coord()) - set(system.coords)
        if extra:
            raise ValueError(f"Unknown coordinates in router_layout: {sorted(extra)}.")
        routers = self.router_layout.routers()
        if not set(self.router_chi_by_router) - {"*"} <= set(routers):
            raise ValueError(f"Router bond dimensions must name routers of the layout: {sorted(routers)}.")
        if "*" not in self.router_chi_by_router:
            missing = [name for name, ancestors in routers.items() if not any(key in self.router_chi_by_router for key in (name, *ancestors))]
            if missing:
                raise ValueError(f"router_chi_by_router must set '*' or cover these routers: {missing}.")

    def chain_max_len(self, anchor: str, n_coeffs: int) -> int:
        """Return the anchor's maximum chain length, else the '*' entry, else 'n_coeffs'."""
        return self.chain_max_len_by_coord.get(anchor, self.chain_max_len_by_coord.get("*", n_coeffs))

    def chi_prof(self, anchor: str) -> ChiProfile:
        """Return the anchor's bond prof, else the '*' entry."""
        return self.chi_prof_by_coord[anchor if anchor in self.chi_prof_by_coord else "*"]

    def fock_dims(self, anchor: str, chain_len: int) -> tuple[int, ...]:
        """Expand the anchor's Fock prof (else the '*' entry) to 'chain_len' sites by repeating its final entry."""
        key = anchor if anchor in self.fock_dim_prof_by_coord else "*"
        prof = self.fock_dim_prof_by_coord[key]
        if len(prof) > chain_len:
            raise ValueError(f"fock_dim_prof_by_coord[{key!r}] has length {len(prof)} > chain_len={chain_len}.")
        return prof + (prof[-1],) * (chain_len - len(prof))
