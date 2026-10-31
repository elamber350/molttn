from ..backend import Array
from ._einsum import _awa_sandwich_labels, _labeled_einsum
from ._sparse_diagonal import _site_sparse_diagonal_form, _sparse_diagonal_env_toward_child, _sparse_diagonal_env_toward_parent
from .tensor_product_trees import TreeTNO, TreeTNS
from .topology import Site, TreeTopology

_ROOT_DUMMY_PARENT: Site = "__root_parent__"


def _neighbor_ids_for_site(topology: TreeTopology, site: Site) -> tuple[Site, ...]:
    """Returns tuple of Sites for the neighbors of 'site' in axis order convention.

    We return a dummy parent to root here to maintain the axis order convention (parent, child1, ..., childN) throughout.
    This way downstream contraction logic doesn't need special handling for the root.
    It's also worth noting that a dummy child isn't needed for leaf sites either since downstream contraction logic already supports a variable number of children, including zero.
    """
    parent = topology.parent_of(site)
    root_safe_parent = _ROOT_DUMMY_PARENT if parent is None else parent
    return (root_safe_parent, *topology.children_of(site))


def _env_by_neighbor_for_site(
    topology: TreeTopology, site: Site, parent_env: Array | None, child_env_by_site: dict[Site, Array], *, target_neighbor: Site | None = None
) -> dict[Site, Array]:
    """Return dict mapping neighbor Sites to their AA/AWA envs (excluding the optional 'target_neighbor').

    Note that we choose to return a dict, as opposed to an axis-ordered tuple of the envs.
    This lets callers easily omit the target interface, without having to track the omitted axis.
    """
    neighbors = _neighbor_ids_for_site(topology, site)
    if target_neighbor is not None and target_neighbor not in neighbors:
        raise ValueError(f"target_neighbor {target_neighbor!r} is not adjacent to site {site!r}.")

    parent = topology.parent_of(site)
    parent_key = _ROOT_DUMMY_PARENT if parent is None else parent
    env_by_neighbor: dict[Site, Array] = {}
    for neighbor in neighbors:
        if neighbor == target_neighbor:
            continue
        if neighbor == parent_key:
            if parent_env is None:
                raise ValueError(f"Missing parent env for site {site!r}.")
            env_by_neighbor[neighbor] = parent_env
        else:
            env_by_neighbor[neighbor] = child_env_by_site[neighbor]
    return env_by_neighbor


def _compute_awa_child_envs(tns: TreeTNS, tno: TreeTNO) -> dict[Site, Array]:
    """Initialize/form dict mapping Sites to the AWA env consumed by their parent site."""
    awa_child_env_by_site: dict[Site, Array] = {}
    for site in tns.topology.children_first_sites():
        awa_child_env_by_site[site] = _compute_awa_child_env_for_site(tns, tno, site, awa_child_env_by_site)
    return awa_child_env_by_site


def _compute_awa_child_env_for_site(tns: TreeTNS, tno: TreeTNO, site: Site, awa_child_env_by_site: dict[Site, Array]) -> Array:
    """Returns the AWA subtree env for 'site' (open to its parent)."""
    parent = tns.topology.parent_of(site)
    target_neighbor = _ROOT_DUMMY_PARENT if parent is None else parent
    env_by_neighbor = _env_by_neighbor_for_site(tns.topology, site, None, awa_child_env_by_site, target_neighbor=target_neighbor)
    return _compute_awa_env_toward_neighbor(tns, tno, site, target_neighbor, env_by_neighbor)


def _compute_awa_parent_env_for_child(tns: TreeTNS, tno: TreeTNO, site: Site, child: Site, awa_parent_env: Array, awa_child_env_by_site: dict[Site, Array]) -> Array:
    """Returns the parent-side AWA env for 'child'."""
    env_by_neighbor = _env_by_neighbor_for_site(tns.topology, site, awa_parent_env, awa_child_env_by_site, target_neighbor=child)
    return _compute_awa_env_toward_neighbor(tns, tno, site, child, env_by_neighbor)


def _compute_awa_env_toward_neighbor(tns: TreeTNS, tno: TreeTNO, site: Site, target_neighbor: Site, awa_env_by_neighbor: dict[Site, Array]) -> Array:
    """Returns the 3-legged AWA env of 'target_neighbor' coming from 'site'.

    Flow:
        1. Gather the local AWA + neighbor env sandwich labels.
        2. Perform local AWA + neighbor envs contraction (excluding target_neighbor).
    """
    neighbors = _neighbor_ids_for_site(tns.topology, site)
    if target_neighbor not in neighbors:
        raise ValueError(f"target_neighbor {target_neighbor!r} not adjacent to site {site!r}.")

    a_tensor = tns.site_tensors[site]
    w_tensor = tno.site_tensors[site]

    sparse_diagonal = _site_sparse_diagonal_form(tns.topology, tno, site)
    if sparse_diagonal is not None:
        parent, *children = neighbors
        if target_neighbor == parent:
            return _sparse_diagonal_env_toward_parent(awa_env_by_neighbor[children[0]] if children else None, sparse_diagonal, a_tensor)
        return _sparse_diagonal_env_toward_child(awa_env_by_neighbor[parent], sparse_diagonal, a_tensor)

    virtual_labels_by_neighbor, phys_out_label, phys_in_label = _awa_sandwich_labels(neighbors)

    a_conj_labels = [virtual_labels_by_neighbor[n][0] for n in neighbors] + [phys_out_label]
    w_labels = [virtual_labels_by_neighbor[n][1] for n in neighbors] + [phys_out_label, phys_in_label]
    a_labels = [virtual_labels_by_neighbor[n][2] for n in neighbors] + [phys_in_label]

    operands: list[tuple[Array, list[int]]] = [(a_tensor.conj(), a_conj_labels), (w_tensor, w_labels), (a_tensor, a_labels)]

    for neighbor in neighbors:
        if neighbor == target_neighbor:
            continue
        operands.append((awa_env_by_neighbor[neighbor], virtual_labels_by_neighbor[neighbor]))

    return _labeled_einsum(operands, output_labels=virtual_labels_by_neighbor[target_neighbor])
