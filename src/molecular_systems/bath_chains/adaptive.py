from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from treetn import validate
from treetn.backend import array_module
from treetn.networks import TreeTNO, TreeTNS, embed_chi, zero_pad_tensor_axis
from treetn.networks.topology import Site

from .layout import ChainBranch
from .observables import fock_edge_label, fock_occ_label

# dict[str, complex] is dict mapping measurement label to latest measurement value
Hook = Callable[[TreeTNS, TreeTNO, dict[str, complex]], bool]


@dataclass(frozen=True, kw_only=True)
class FockGrowth:
    """Add 'step' empty levels to a site when its normalized population 'offset' levels below its top state exceeds 'thresh'.

    With Fock growth disabled, edge populations are recorded at offset 0 (the top state).
    """

    thresh: float
    offset: int
    step: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "thresh", validate(self.thresh, gt=0, lt=1, name="FockGrowth.thresh"))
        object.__setattr__(self, "offset", validate(self.offset, dtype=int, ge=0, name="FockGrowth.offset"))
        object.__setattr__(self, "step", validate(self.step, dtype=int, ge=1, name="FockGrowth.step"))


@dataclass(frozen=True, kw_only=True)
class ChainGrowth:
    """Start each chain with 'init_len' active sites and activate up to 'step' more when the occupation
    'offset' sites before the active tail exceeds 'thresh'.

    Chains with long-range profiles also start with enough sites to capture at least 'lrc_prof_cap_frac'
    of each profile's summed squared coupling (0 to 1, inclusive); None disables that adjustment.
    """

    init_len: int
    lrc_prof_cap_frac: float | None
    thresh: float
    offset: int
    step: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "init_len", validate(self.init_len, dtype=int, ge=1, name="ChainGrowth.init_len"))
        if self.lrc_prof_cap_frac is not None:
            object.__setattr__(self, "lrc_prof_cap_frac", validate(self.lrc_prof_cap_frac, ge=0, le=1, name="ChainGrowth.lrc_prof_cap_frac"))
        object.__setattr__(self, "thresh", validate(self.thresh, gt=0, lt=1, name="ChainGrowth.thresh"))
        object.__setattr__(self, "offset", validate(self.offset, dtype=int, ge=0, name="ChainGrowth.offset"))
        object.__setattr__(self, "step", validate(self.step, dtype=int, ge=1, name="ChainGrowth.step"))


def make_fock_grow_hook(
    w_factory_by_site: Mapping[Site, Callable[[int], np.ndarray]],
    fock_growth: FockGrowth | None,
    *,
    min_dim_by_site: Mapping[Site, int] | None = None,
) -> Hook | None:
    """Build a before-step hook that adds empty levels to flagged sites. Sites below 'min_dim_by_site' are inactive chain sites and are left to the chain-growth hook."""
    if fock_growth is None:
        return None
    min_dim_by_site = min_dim_by_site or {}

    def grow(tns: TreeTNS, tno: TreeTNO, measurements: dict[str, complex]) -> bool:
        states, ops = {}, {}
        for site, builder in w_factory_by_site.items():
            tensor = tns.site_tensors[site]
            if measurements[fock_edge_label(site, fock_edge_offset=fock_growth.offset)].real > fock_growth.thresh and tensor.shape[-1] >= min_dim_by_site.get(site, 0):
                new_dim = tensor.shape[-1] + fock_growth.step
                states[site] = zero_pad_tensor_axis(tensor, axis=-1, new_dim=new_dim)
                ops[site] = array_module(tensor).asarray(builder(new_dim))
        tns.site_tensors.update(states)
        tno.site_tensors.update(ops)
        return bool(states)

    return grow


def initial_chain_lengths(branches: Sequence[ChainBranch], *, chain_init_len: int, lrc_prof_cap_frac: float | None) -> dict[str, int]:
    """Active sites per branch: 'chain_init_len', or for branches with LRC profiles the fewest sites capturing at least 'lrc_prof_cap_frac' of each profile's sum of squared coefficients."""
    lengths = {}
    for branch in branches:
        n = len(branch.sites)
        length = chain_init_len
        for lrc_prof in branch.coeffs.lrc_profs if lrc_prof_cap_frac is not None else ():
            tail = np.cumsum(lrc_prof[::-1] ** 2)[::-1]
            length = max(length, int(np.count_nonzero(tail > (1 - lrc_prof_cap_frac) * tail[0])))
        lengths[branch.anchor] = min(length, n)
    return lengths


def initial_chain_fock_dims(branches: Sequence[ChainBranch], lengths: Mapping[str, int]) -> dict[Site, int]:
    """Resolve physical dimensions, keeping inactive tails at dimension one."""
    dimensions = {}
    for branch in branches:
        length = lengths[branch.anchor]
        if min(branch.fock_dims[length:], default=2) < 2:
            raise ValueError(f"Inactive sites on branch {branch.anchor} need Fock dimensions of at least two.")
        dimensions.update({site: dim if i < length else 1 for i, (site, dim) in enumerate(zip(branch.sites, branch.fock_dims, strict=True))})
    return dimensions


def make_chain_grow_hook(
    branches: Sequence[ChainBranch],
    w_factory_by_site: Mapping[Site, Callable[[int], np.ndarray]],
    chain_growth: ChainGrowth,
    *,
    requested_chi_by_bond: dict[tuple[Site, Site], int],
) -> Hook:
    """Activate up to 'chain_growth.step' dimension-one sites per chain when occupation 'chain_growth.offset' sites before the last active site exceeds 'chain_growth.thresh'."""

    def grow(tns: TreeTNS, tno: TreeTNO, measurements: dict[str, complex]) -> bool:
        grown = False
        for branch in branches:
            # Inactive sites are those still below their configured dimension (one, versus at least two).
            dormant = [tns.site_tensors[site].shape[-1] < dim for site, dim in zip(branch.sites, branch.fock_dims)]
            active = dormant.index(True) if True in dormant else len(branch.sites)
            if active < len(branch.sites) and measurements[fock_occ_label(branch.sites[max(active - 1 - chain_growth.offset, 0)])].real > chain_growth.thresh:
                for i in range(active, min(active + chain_growth.step, len(branch.sites))):
                    site, dim = branch.sites[i], branch.fock_dims[i]
                    tns.site_tensors[site] = zero_pad_tensor_axis(tns.site_tensors[site], axis=-1, new_dim=dim)
                    tno.site_tensors[site] = array_module(tno.site_tensors[site]).asarray(w_factory_by_site[site](dim))
                grown = True
        if grown:
            tns.site_tensors.update(embed_chi(tns, requested_chi_by_bond=requested_chi_by_bond).site_tensors)
        return grown

    return grow


def combine_hooks(*hooks: Hook | None) -> Hook | None:
    """Fock growth before chain growth: a just-activated site still carries its dimension-one measurements."""
    hooks = tuple(hook for hook in hooks if hook is not None)
    if not hooks:
        return None
    return lambda tns, tno, measurements: any([hook(tns, tno, measurements) for hook in hooks])
