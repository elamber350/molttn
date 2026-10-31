from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypeVar

from ..backend import Array, ResolvedBackendName, array_module, array_to_backend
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


@dataclass
class TreeTNO:
    topology: TreeTopology
    site_tensors: dict[Site, Array]

    def __post_init__(self) -> None:
        from ._validation import _validate_tree_tno_shapes

        _validate_tree_tno_shapes(self.topology, self.site_tensors)

    @property
    def phys_dim_by_site(self) -> dict[Site, int]:
        return _infer_ttn_phys_dims(self.topology, self.site_tensors)


TreeTensorNetwork = TypeVar("TreeTensorNetwork", TreeTNS, TreeTNO)


def _ttn_to_backend(ttn: TreeTensorNetwork, backend: ResolvedBackendName) -> TreeTensorNetwork:
    site_tensors = {site: array_to_backend(tensor, backend) for site, tensor in ttn.site_tensors.items()}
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
