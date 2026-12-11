from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, TypeVar

import numpy as np

from ..backend import Array, ResolvedBackendName, array_module, array_to_backend, to_numpy
from .topology import Site, TreeTopology


@dataclass
class TreeTNS:
    topology: TreeTopology
    site_tensors: dict[Site, Array]

    @classmethod
    def from_product_state(cls, topology: TreeTopology, state_by_site: Mapping[Site, Array]) -> "TreeTNS":
        """Build a bond-dimension-one TreeTNS from local state vectors."""
        if set(state_by_site) != set(topology.sites):
            raise ValueError("state_by_site must contain exactly the topology sites.")

        site_tensors: dict[Site, Array] = {}
        for site in topology.sites:
            state = state_by_site[site]
            if state.ndim != 1:
                raise ValueError(f"State at {site!r} must be a vector, got rank {state.ndim}.")
            virtual_shape = (1,) * (1 + len(topology.children_of(site)))
            site_tensors[site] = state.copy().reshape(virtual_shape + state.shape)
        return cls(topology=topology, site_tensors=site_tensors)

    def __post_init__(self) -> None:
        from ._validation import _validate_tree_tns_shapes

        _validate_tree_tns_shapes(self.topology, self.site_tensors)

    @property
    def phys_dim_by_site(self) -> dict[Site, int]:
        return _infer_ttn_phys_dims(self.topology, self.site_tensors)

    @property
    def chi_by_bond(self) -> dict[tuple[Site, Site], int]:
        return _infer_ttn_chi(self.topology, self.site_tensors)

    def copy(self) -> "TreeTNS":
        """Return a copy with independent tensor storage and shared topology."""
        return TreeTNS(topology=self.topology, site_tensors={site: tensor.copy() for site, tensor in self.site_tensors.items()})

    def canonicalize(self, site: Site | None = None) -> "TreeTNS":
        """Move the orthogonality center to 'site' in place, defaulting to the root."""
        from ._tensor_ops import _contract_matrix_into_axis, _qr_tensor

        topology = self.topology
        site = topology.root if site is None else site
        if site not in self.site_tensors:
            raise ValueError(f"Site {site!r} is not in the TreeTNS.")

        for current in topology.children_first_sites():
            parent = topology.parent_of(current)
            if parent is None:
                continue
            q_tensor, c_tensor = _qr_tensor(self.site_tensors[current], 0)
            self.site_tensors[current] = q_tensor
            parent_axis = topology.child_axis_index(parent, current)
            self.site_tensors[parent] = _contract_matrix_into_axis(self.site_tensors[parent], c_tensor, parent_axis)

        path = []
        while site != topology.root:
            path.append(site)
            site = topology.parent_of(site)

        for child in reversed(path):
            parent = topology.parent_of(child)
            child_axis = topology.child_axis_index(parent, child)
            q_tensor, c_tensor = _qr_tensor(self.site_tensors[parent], child_axis)
            self.site_tensors[parent] = q_tensor
            self.site_tensors[child] = _contract_matrix_into_axis(self.site_tensors[child], c_tensor, 0)
        return self

    def apply_local_operator(self, site: Site, operator: Array) -> "TreeTNS":
        """Apply an operator to one physical site in place."""
        if site not in self.site_tensors:
            raise ValueError(f"Site {site!r} is not in the TreeTNS.")

        tensor = self.site_tensors[site]
        xp = array_module(tensor)
        operator = xp.asarray(operator)
        phys_dim = tensor.shape[-1]
        if operator.shape != (phys_dim, phys_dim):
            raise ValueError(f"Operator at {site!r} must have shape ({phys_dim}, {phys_dim}), got {operator.shape}.")
        self.site_tensors[site] = xp.einsum("OI,...I->...O", operator, tensor, optimize=True)
        return self

    def normalize(self) -> float:
        """Normalize this state in place and return its previous norm."""
        from ._contractions import _compute_aa_child_envs

        root = self.topology.root
        norm_squared = float(_compute_aa_child_envs(self)[root].real.item())
        if norm_squared <= 0.0:
            raise ValueError("Cannot normalize a zero-norm TreeTNS.")
        norm = norm_squared**0.5
        self.site_tensors[root] = self.site_tensors[root] / norm
        return norm


@dataclass(frozen=True, eq=False)
class BandedTensor:
    """TNO site tensor stored as diagonals[..., i, O] = W[..., O, O + offsets[i]], zero where O + offsets[i] falls outside [0, d).

    Memory scales with d rather than d^2: a bosonic site built from 1, b, b^dag and n occupies the diagonals I - O = -1, 0, 1,
    and a dense W at d = 5000 would hold 25e6 entries per operator.
    O is last so each diagonal's values are contiguous.
    It reports the dense tensor's shape, so TNO validation and bookkeeping treat it like the array it replaces.
    Non-branching sites contract it directly (networks.sparse_tno.banded); dense contraction paths call todense().
    """

    diagonals: Array
    offsets: tuple[int, ...]

    def __post_init__(self) -> None:
        offsets = tuple(int(offset) for offset in self.offsets)
        if self.diagonals.ndim < 2 or self.diagonals.shape[-2] != len(offsets) or len(set(offsets)) != len(offsets):
            raise ValueError(f"BandedTensor needs diagonals[..., len(offsets), d] with distinct offsets; got shape {self.diagonals.shape} and offsets {offsets}.")
        object.__setattr__(self, "offsets", offsets)

    @classmethod
    def from_dense(cls, dense: Array, offsets: Sequence[int] | None = None) -> "BandedTensor":
        """Diagonals of dense[..., O, I] at 'offsets', by default every diagonal holding a nonzero entry; entries off those diagonals are dropped."""
        xp = array_module(dense)
        d = dense.shape[-1]
        offsets = _nonzero_offsets(dense) if offsets is None else tuple(offsets)
        diagonals = xp.zeros((*dense.shape[:-2], len(offsets), d), dtype=dense.dtype)
        for i, offset in enumerate(offsets):
            # diagonal(offset)[k] is W[k, k + offset] for offset >= 0, else W[k - offset, k]; place it at output row O.
            start = max(-offset, 0)
            diagonals[..., i, start : start + d - abs(offset)] = xp.diagonal(dense, offset, axis1=-2, axis2=-1)
        return cls(diagonals, offsets)

    @property
    def shape(self) -> tuple[int, ...]:
        d = self.diagonals.shape[-1]
        return (*self.diagonals.shape[:-2], d, d)

    @property
    def ndim(self) -> int:
        return self.diagonals.ndim

    @property
    def dtype(self):
        return self.diagonals.dtype

    @cached_property
    def offsets_array(self) -> Array:
        """int32 copy of 'offsets' on the diagonals' backend, for the CuPy kernel."""
        return array_module(self.diagonals).asarray(self.offsets, dtype=np.int32)

    def todense(self) -> Array:
        xp = array_module(self.diagonals)
        d = self.diagonals.shape[-1]
        dense = xp.zeros(self.shape, dtype=self.dtype)
        rows = xp.arange(d)
        for i, offset in enumerate(self.offsets):
            lo, hi = max(-offset, 0), min(d, d - offset)
            dense[..., rows[lo:hi], rows[lo:hi] + offset] = self.diagonals[..., i, lo:hi]
        return dense

    def copy(self) -> "BandedTensor":
        return BandedTensor(self.diagonals.copy(), self.offsets)

    def to_backend(self, backend: ResolvedBackendName) -> "BandedTensor":
        return BandedTensor(array_to_backend(self.diagonals, backend), self.offsets)


def _nonzero_offsets(dense: Array) -> tuple[int, ...]:
    """Offsets I - O of the diagonals of dense[..., O, I] that hold a nonzero entry."""
    xp = array_module(dense)
    mask = dense != 0
    if dense.ndim > 2:
        mask = xp.any(mask, axis=tuple(range(dense.ndim - 2)))
    rows, cols = np.nonzero(to_numpy(mask))
    return tuple(int(offset) for offset in np.unique(cols - rows))


def tno_tensor_to_backend(tensor: Array | BandedTensor, backend: ResolvedBackendName) -> Array | BandedTensor:
    """Return a TNO site tensor (dense or banded) on 'backend'."""
    return tensor.to_backend(backend) if isinstance(tensor, BandedTensor) else array_to_backend(tensor, backend)


def tno_tensors_equal(a: Array | BandedTensor, b: Array | BandedTensor) -> bool:
    """Exact equality of two TNO site tensors; a banded and a dense tensor are compared densely."""
    if isinstance(a, BandedTensor) and isinstance(b, BandedTensor):
        return a.offsets == b.offsets and a.shape == b.shape and np.array_equal(to_numpy(a.diagonals), to_numpy(b.diagonals))
    a, b = (t.todense() if isinstance(t, BandedTensor) else t for t in (a, b))
    return a.shape == b.shape and np.array_equal(to_numpy(a), to_numpy(b))


@dataclass
class TreeTNO:
    topology: TreeTopology
    site_tensors: dict[Site, Array | BandedTensor]
    # Per-site (tensor, sparse form) built by networks.sparse_tno; an entry is reused only while its tensor object is unchanged.
    _sparse_form_cache: dict[Site, tuple[Array | BandedTensor, Any]] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        from ._validation import _validate_tree_tno_shapes

        _validate_tree_tno_shapes(self.topology, self.site_tensors)

    @property
    def phys_dim_by_site(self) -> dict[Site, int]:
        return _infer_ttn_phys_dims(self.topology, self.site_tensors)


TreeTensorNetwork = TypeVar("TreeTensorNetwork", TreeTNS, TreeTNO)


def _ttn_to_backend(ttn: TreeTensorNetwork, backend: ResolvedBackendName) -> TreeTensorNetwork:
    site_tensors = {site: tno_tensor_to_backend(tensor, backend) for site, tensor in ttn.site_tensors.items()}
    return type(ttn)(topology=ttn.topology, site_tensors=site_tensors)


def _infer_ttn_phys_dims(topology: TreeTopology, site_tensors: dict[Site, Array]) -> dict[Site, int]:
    return {site: site_tensors[site].shape[-1] for site in topology.sites}


def _infer_ttn_chi(topology: TreeTopology, site_tensors: dict[Site, Array]) -> dict[tuple[Site, Site], int]:
    chi_by_bond: dict[tuple[Site, Site], int] = {}
    for parent, child in topology.bonds():
        parent_axis = topology.child_axis_index(parent, child)
        parent_dim = site_tensors[parent].shape[parent_axis]
        child_dim = site_tensors[child].shape[0]
        if parent_dim != child_dim:
            raise ValueError(f"Bond dim mismatch on ({parent!r}, {child!r}): parent-child axis dim={parent_dim}, child-parent axis dim={child_dim}.")
        chi_by_bond[(parent, child)] = parent_dim
    return chi_by_bond
