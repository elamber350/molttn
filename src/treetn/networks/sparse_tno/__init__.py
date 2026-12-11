"""Contraction fast paths for TNO site tensors with known zero structure.

Each path reproduces the dense einsum of effective_hams / environments while skipping work on known zeros:
    banded: a site with at most one child whose W is stored as a BandedTensor (few diagonals of the physical matrix).
    fibers: a branching root whose W terms each act on at most one child subtree.
"""

from typing import TypeAlias

from ...backend import Array
from ..tensor_product_trees import BandedTensor, TreeTNO
from ..topology import Site
from .banded import _apply_banded_site_effective_ham, _compute_banded_awa_env_toward_child, _compute_banded_awa_env_toward_parent
from .fibers import FiberForm, _apply_fiber_site_effective_ham, _compute_fiber_awa_env_toward_neighbor, _fiber_form

SparseForm: TypeAlias = BandedTensor | FiberForm


def _sparse_form_for_site(tno: TreeTNO, site: Site) -> SparseForm | None:
    """Sparse form of the TNO tensor at 'site', or None when the dense einsum should be used.

    A stored BandedTensor is its own form. Other forms are cached on 'tno' and rebuilt when the site's tensor is replaced by a new object.
    A fiber form copies W's values, so after editing a tensor in place, clear tno._sparse_form_cache (evolve() does this after update_tdep_ham).
    """
    w_tensor = tno.site_tensors[site]
    cached = tno._sparse_form_cache.get(site)
    if cached is not None and cached[0] is w_tensor:
        return cached[1]
    n_children = len(tno.topology.children_of(site))
    if n_children <= 1:
        form = w_tensor if isinstance(w_tensor, BandedTensor) else None
    elif tno.topology.parent_of(site) is None:
        form = _fiber_form(w_tensor, n_children=n_children)
    else:
        form = None
    tno._sparse_form_cache[site] = (w_tensor, form)
    return form


def _apply_sparse_site_effective_ham(sparse_form: SparseForm, neighbors: tuple[Site, ...], awa_env_by_neighbor: dict[Site, Array], a_tensor: Array) -> Array:
    """Returns H_eff[site] applied to 'a_tensor', using the site's sparse form; 'neighbors' is (parent, *children)."""
    if isinstance(sparse_form, BandedTensor):
        parent, *children = neighbors
        return _apply_banded_site_effective_ham(awa_env_by_neighbor[parent], awa_env_by_neighbor[children[0]] if children else None, sparse_form, a_tensor)
    return _apply_fiber_site_effective_ham(sparse_form, neighbors, awa_env_by_neighbor, a_tensor)


def _compute_sparse_awa_env_toward_neighbor(sparse_form: SparseForm, neighbors: tuple[Site, ...], awa_env_by_neighbor: dict[Site, Array], a_tensor: Array, target_neighbor: Site) -> Array:
    """Returns the AWA env of 'target_neighbor', using the site's sparse form; 'awa_env_by_neighbor' holds the other neighbors' envs."""
    if isinstance(sparse_form, BandedTensor):
        parent, *children = neighbors
        if target_neighbor == parent:
            return _compute_banded_awa_env_toward_parent(awa_env_by_neighbor[children[0]] if children else None, sparse_form, a_tensor)
        return _compute_banded_awa_env_toward_child(awa_env_by_neighbor[parent], sparse_form, a_tensor)
    return _compute_fiber_awa_env_toward_neighbor(sparse_form, neighbors, awa_env_by_neighbor, a_tensor, target_neighbor)
