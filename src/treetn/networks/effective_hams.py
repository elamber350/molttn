from collections.abc import Callable

from ..backend import Array, array_module
from ._einsum import _awa_sandwich_labels, _labeled_einsum
from .environments import _env_by_neighbor_for_site, _neighbor_ids_for_site
from .sparse_tno import SparseForm, _apply_sparse_site_effective_ham, _sparse_form_for_site
from .tensor_product_trees import BandedTensor, TreeTNO
from .topology import Site, TreeTopology


def _apply_site_effective_ham(
    topology: TreeTopology, tno: TreeTNO, site: Site, awa_parent_env: Array, awa_child_env_by_site: dict[Site, Array], a_tensor: Array, *, sparse_form: SparseForm | None = None
) -> Array:
    """Returns the effective Hamiltonian H_eff[site] applied to 'a_tensor'.

    'sparse_form' is the sparse form of tno.site_tensors[site] (see sparse_tno._sparse_form_for_site); when given, it replaces the dense einsum.

    Example:
        For neighbors ("p", "d", "e"), the operands use the following index labels:

            w_tensor:       [1, 4, 7, 9, 10]
            a_tensor:       [2, 5, 8, 10]
            p env:          [0, 1, 2]
            d env:          [3, 4, 5]
            e env:          [6, 7, 8]

        Output index labels are [0, 3, 6, 9]; one virtual per neighbor and one physical.
    """
    awa_env_by_neighbor = _env_by_neighbor_for_site(topology, site, awa_parent_env, awa_child_env_by_site)
    neighbors: tuple[Site, ...] = _neighbor_ids_for_site(topology, site)
    if sparse_form is not None:
        return _apply_sparse_site_effective_ham(sparse_form, neighbors, awa_env_by_neighbor, a_tensor)

    w_tensor = tno.site_tensors[site]
    if isinstance(w_tensor, BandedTensor):
        w_tensor = w_tensor.todense()
    virtual_labels_by_neighbor, phys_out_label, phys_in_label = _awa_sandwich_labels(neighbors)

    output_labels = [virtual_labels_by_neighbor[n][0] for n in neighbors] + [phys_out_label]
    w_labels = [virtual_labels_by_neighbor[n][1] for n in neighbors] + [phys_out_label, phys_in_label]
    a_tensor_labels = [virtual_labels_by_neighbor[n][2] for n in neighbors] + [phys_in_label]

    operands: list[tuple[Array, list[int]]] = [(w_tensor, w_labels), (a_tensor, a_tensor_labels)]

    for neighbor in neighbors:
        operands.append((awa_env_by_neighbor[neighbor], virtual_labels_by_neighbor[neighbor]))

    return _labeled_einsum(operands, output_labels=output_labels)


def _apply_bond_effective_ham(parent_env: Array, child_env: Array, bond_tensor: Array) -> Array:
    """K_eff c: parent_env[A, p, a] bond_tensor[a, b] child_env[B, p, b] -> [A, B]."""
    xp = array_module(parent_env, child_env, bond_tensor)
    return xp.einsum("Apa,ab,Bpb->AB", parent_env, bond_tensor, child_env, optimize=True)


def _make_site_effective_ham(topology: TreeTopology, tno: TreeTNO, site: Site, awa_parent_env_of_site: Array, awa_child_env_by_site: dict[Site, Array]) -> Callable[[Array], Array]:
    # Cached on the TNO; replaced tensors (basis growth) are rebuilt, and evolve() clears the cache after in-place Hamiltonian updates.
    sparse_form = _sparse_form_for_site(tno, site)

    def operator(a_tensor: Array) -> Array:
        return _apply_site_effective_ham(topology, tno, site, awa_parent_env_of_site, awa_child_env_by_site, a_tensor, sparse_form=sparse_form)

    return operator


def _make_bond_effective_ham(parent_env: Array, child_env: Array) -> Callable[[Array], Array]:
    def operator(bond_tensor: Array) -> Array:
        return _apply_bond_effective_ham(parent_env, child_env, bond_tensor)

    return operator
