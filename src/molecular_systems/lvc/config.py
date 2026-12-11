from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from chain_mapping.shared import is_label
from treetn import validate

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


OBBDimProf = int | tuple[tuple[int, int], ...] | ChiProfile


def _normalize_obb_dim_prof(prof: OBBDimProf, name: str) -> OBBDimProf:
    """Validate one chain's OBB dimensions: an int, (first_index, dim) steps starting at index 0, or a ChiProfile."""
    if isinstance(prof, ChiProfile):
        return prof
    if isinstance(prof, (list, tuple)):
        steps = tuple((validate(first, dtype=int, ge=0, name=f"{name} first_index"), validate(dim, dtype=int, ge=1, name=name)) for first, dim in prof)
        if not steps or steps[0][0] != 0 or any(a >= b for (a, _), (b, _) in zip(steps, steps[1:])):
            raise ValueError(f"{name} steps must start at index 0 with strictly increasing first indices.")
        return steps
    return validate(prof, dtype=int, ge=1, name=name)


@dataclass(frozen=True)
class RouterLayout:
    """Scalar routers between the electronic root and its bath chains.

    'tree' maps router names to sequences of children: strings are chain coordinates, and dictionaries define child routers.
    Both can appear in the same sequence.
    Chains whose coordinates appear nowhere attach to the root.
    The declared tree is used directly; empty routers are omitted.
    """

    tree: Mapping = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.routers()
        self.router_of_coord()

    def routers(self) -> dict[str, tuple[str, ...]]:
        """Return every declared router with its ancestors, outermost first."""
        out = {}

        def walk(tree, ancestors):
            if not isinstance(tree, Mapping):
                raise ValueError("A router tree must map router names to child sequences.")
            for name, members in tree.items():
                if not is_label(name):
                    raise ValueError("Router names must be labels of letters, digits and underscores.")
                if name in out:
                    raise ValueError(f"Router {name} appears more than once.")
                if not isinstance(members, (tuple, list)):
                    raise ValueError(f"Router {name} children must be a sequence of chain strings and router dictionaries.")
                out[name] = ancestors
                for child in members:
                    if isinstance(child, Mapping):
                        walk(child, (*ancestors, name))
                    elif not isinstance(child, str):
                        raise ValueError(f"Router {name} children must be chain strings or router dictionaries.")

        walk(self.tree, ())
        return out

    def router_of_coord(self) -> dict[str, str]:
        """Return the declared router of each listed coordinate."""
        out = {}

        def walk(tree):
            for name, members in tree.items():
                for child in members:
                    if isinstance(child, Mapping):
                        walk(child)
                    else:
                        if child in out:
                            raise ValueError(f"Coordinate {child} appears in more than one router.")
                        out[child] = name

        walk(self.tree)
        return out


@dataclass(frozen=True, kw_only=True)
class TTNConfig:
    """Tree layout, bond dimensions, Fock dimensions and maximum chain lengths.

    Every field is required. Chain dictionaries are keyed by the system's coordinates or '*';
    an exact coordinate entry takes precedence over '*'. Fock and bond profs must cover every
    coordinate; each prof repeats its final entry. Unspecified maximum lengths use all coefficients.
    'router_layout=RouterLayout()' attaches every chain to the root. Each router uses its own
    'router_chi_by_router' entry, else its nearest named ancestor's, else '*'; every router must be covered.
    Fock dims are initial dims; ChainGrowth and FockGrowth control adaptive growth.
    Optimized boson basis (OBB): the first 'obb_len_by_coord' sites of each chain (default 0; any count past the chain's end splits
    every site) get a leaf whose bond, the site's optimized local basis, follows the Fock dimension up to the OBB dimension from 'obb_dim_prof_by_coord':
    an int, (first_index, dim) steps such as ((0, 128), (20, 64)), or a ChiProfile tapered over the split sites. Pass {} for both to disable it.
    Model-dependent checks run during assembly.
    """

    router_layout: RouterLayout
    router_chi_by_router: dict[str, int]
    chain_max_len_by_coord: dict[str, int]
    fock_dim_prof_by_coord: dict[str, tuple[int, ...]]
    chi_prof_by_coord: dict[str, ChiProfile]
    obb_len_by_coord: dict[str, int]
    obb_dim_prof_by_coord: dict[str, OBBDimProf]

    def __post_init__(self) -> None:
        if not isinstance(self.router_layout, RouterLayout):
            raise ValueError("router_layout must be a RouterLayout.")
        if any(not isinstance(t, ChiProfile) for t in self.chi_prof_by_coord.values()):
            raise ValueError("Bond profs must be ChiProfile instances.")
        max_len_by_coord = {key: validate(value, dtype=int, ge=1, name=f"chain_max_len_by_coord[{key}]") for key, value in self.chain_max_len_by_coord.items()}
        profs = {key: _normalize_fock_dim_prof(prof, f"fock_dim_prof_by_coord[{key}]") for key, prof in self.fock_dim_prof_by_coord.items()}
        router_dims = {key: validate(value, dtype=int, ge=1, name=f"router_chi_by_router[{key}]") for key, value in self.router_chi_by_router.items()}
        obb_lens = {key: validate(value, dtype=int, ge=0, name=f"obb_len_by_coord[{key}]") for key, value in self.obb_len_by_coord.items()}
        obb_dim_profs = {key: _normalize_obb_dim_prof(prof, f"obb_dim_prof_by_coord[{key}]") for key, prof in self.obb_dim_prof_by_coord.items()}
        for name, vals in (
            ("chain_max_len_by_coord", max_len_by_coord),
            ("fock_dim_prof_by_coord", profs),
            ("router_chi_by_router", router_dims),
            ("chi_prof_by_coord", dict(self.chi_prof_by_coord)),
            ("obb_len_by_coord", obb_lens),
            ("obb_dim_prof_by_coord", obb_dim_profs),
        ):
            object.__setattr__(self, name, vals)

    def validate(self, system: ElectronicSystem) -> None:
        """Check system-dependent router names, dimensions and coordinates."""
        for name in ("chain_max_len_by_coord", "fock_dim_prof_by_coord", "chi_prof_by_coord", "obb_len_by_coord", "obb_dim_prof_by_coord"):
            extra = set(getattr(self, name)) - set(system.coords) - {"*"}
            if extra:
                raise ValueError(f"Unknown coordinates in {name}: {sorted(extra)}.")
        for name in ("fock_dim_prof_by_coord", "chi_prof_by_coord"):
            missing = [] if "*" in getattr(self, name) else [coord for coord in system.coords if coord not in getattr(self, name)]
            if missing:
                raise ValueError(f"{name} must set '*' or cover these coordinates: {missing}.")
        missing = [coord for coord in system.coords if self.obb_len(coord) > 0 and coord not in self.obb_dim_prof_by_coord and "*" not in self.obb_dim_prof_by_coord]
        if missing:
            raise ValueError(f"obb_dim_prof_by_coord must set '*' or cover these split coordinates: {missing}.")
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

    def obb_len(self, anchor: str) -> int:
        """Return the anchor's number of OBB-split sites, else the '*' entry, else 0."""
        return self.obb_len_by_coord.get(anchor, self.obb_len_by_coord.get("*", 0))

    def obb_dim_by_site(self, anchor: str, sites: tuple[str, ...]) -> dict[str, int]:
        """Return the OBB dimension of each split site among the anchor's chain 'sites' (empty when the chain is not split)."""
        n = min(self.obb_len(anchor), len(sites))
        if n == 0:
            return {}
        prof = self.obb_dim_prof_by_coord[anchor if anchor in self.obb_dim_prof_by_coord else "*"]
        if isinstance(prof, ChiProfile):
            dims = prof.dims(n)
        elif isinstance(prof, tuple):
            dims = [next(dim for first, dim in reversed(prof) if first <= i) for i in range(n)]
        else:
            dims = [prof] * n
        return dict(zip(sites[:n], dims))

    def fock_dims(self, anchor: str, chain_len: int) -> tuple[int, ...]:
        """Expand the anchor's Fock prof (else the '*' entry) to 'chain_len' sites by repeating its final entry."""
        key = anchor if anchor in self.fock_dim_prof_by_coord else "*"
        prof = self.fock_dim_prof_by_coord[key]
        if len(prof) > chain_len:
            raise ValueError(f"fock_dim_prof_by_coord[{key!r}] has length {len(prof)} > chain_len={chain_len}.")
        return prof + (prof[-1],) * (chain_len - len(prof))
