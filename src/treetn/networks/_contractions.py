from ..backend import Array, array_module
from ._einsum import _aa_sandwich_labels, _labeled_einsum
from .environments import _ROOT_DUMMY_PARENT, _env_by_neighbor_for_site, _neighbor_ids_for_site
from .tensor_product_trees import TreeTNS
from .topology import Site


def _compute_aa_child_envs(tns: TreeTNS) -> dict[Site, Array]:
    """Returns dict mapping Sites of the TreeTNS to their AA envs when child-side.
    Note that the root value is the state's norm squared.
    """
    aa_child_env_by_site: dict[Site, Array] = {}
    topology = tns.topology
    for site in topology.children_first_sites():
        parent = topology.parent_of(site)
        target_neighbor = _ROOT_DUMMY_PARENT if parent is None else parent
        env_by_neighbor = _env_by_neighbor_for_site(topology, site, None, aa_child_env_by_site, target_neighbor=target_neighbor)
        aa_child_env_by_site[site] = _compute_aa_env_toward_neighbor(tns, site, target_neighbor, env_by_neighbor)
    return aa_child_env_by_site


def _compute_aa_env_toward_neighbor(tns: TreeTNS, site: Site, target_neighbor: Site, aa_env_by_neighbor: dict[Site, Array]) -> Array:
    """Contract the local AA sandwich toward one neighbor."""
    operands, virtual_labels_by_neighbor, _, _ = _build_aa_site_operands(tns, site, aa_env_by_neighbor, target_neighbor=target_neighbor, contract_phys=True)
    return _labeled_einsum(operands, output_labels=virtual_labels_by_neighbor[target_neighbor])


def _build_aa_site_operands(
    tns: TreeTNS, site: Site, aa_env_by_neighbor: dict[Site, Array], *, target_neighbor: Site | None, contract_phys: bool = False
) -> tuple[list[tuple[Array, list[int]]], dict[Site, tuple[int, int]], int, int]:
    """Builds the operands for A.conj(), A, and every neighbor env (except target_neighbor's).

    The physical index labels of A.conj() and A are distinct by default so they can be either
    (1) connected through a local operator,
    (2) left open as the two physical indices of a one-site RDM,
    (3) identified to form a direct contraction.

    Returns a tuple containing:
        1. 'operands': A.conj(), A, E_p, E_c1, E_c2, ..., paired with their integer index labels.
            Note: When a local operator is present, _compute_aoa inserts it at index 1.
        2. 'virtual_labels_by_neighbor': dict mapping neighbor Site to its virtual index labels.
        3. 'phys_out_label': Integer index label for the output physical index.
        4. 'phys_in_label': Integer index label for the input physical index.

        Example:
            Consider a site "s" with two neighbors: "p" and "c".
            _build_aa_site_operands(tns, "s", aa_env_by_neighbor, target_neighbor=None) returns

                operands = [
                        (A.conj(), [0, 2, 4]),
                        (A, [1, 3, 5]),
                        (aa_env_by_neighbor["p"], [0, 1]),
                        (aa_env_by_neighbor["c"], [2, 3])
                    ]
                virtual_labels_by_neighbor = {"p": (0, 1), "c": (2, 3)}
                phys_out_label = 4
                phys_in_label = 5

    """
    neighbors = _neighbor_ids_for_site(tns.topology, site)
    if target_neighbor is not None and target_neighbor not in neighbors:
        raise ValueError(f"target_neighbor {target_neighbor!r} is not adjacent to site {site!r}.")

    a_tensor = tns.site_tensors[site]

    virtual_labels_by_neighbor, phys_out_label, phys_in_label = _aa_sandwich_labels(neighbors)

    if contract_phys:
        phys_in_label = phys_out_label

    a_conj_labels = [virtual_labels_by_neighbor[n][0] for n in neighbors] + [phys_out_label]
    a_labels = [virtual_labels_by_neighbor[n][1] for n in neighbors] + [phys_in_label]

    operands: list[tuple[Array, list[int]]] = [(a_tensor.conj(), a_conj_labels), (a_tensor, a_labels)]

    for neighbor in neighbors:
        if neighbor == target_neighbor:
            continue
        operands.append((aa_env_by_neighbor[neighbor], virtual_labels_by_neighbor[neighbor]))

    return operands, virtual_labels_by_neighbor, phys_out_label, phys_in_label


def _compute_aoa(tns: TreeTNS, site: Site, local_operator: Array, aa_env_by_neighbor: dict[Site, Array], *, target_neighbor: Site | None) -> Array:
    """
    If target neighbor == None:
        Returns the expectation value <psi | O[site] | psi>;
            AA_parent_env A O A* AA_child_env_1[site] ... AA_child_env_N[site].
    Else:
        Omits the target neighbor in the above contraction, returning a rank-2 env tensor.
    """
    xp = array_module(tns.site_tensors[site])
    local_operator = xp.asarray(local_operator)

    operands, virtual_labels_by_neighbor, phys_out_label, phys_in_label = _build_aa_site_operands(tns, site, aa_env_by_neighbor, target_neighbor=target_neighbor)
    operands.insert(1, (local_operator, [phys_out_label, phys_in_label]))

    # Fully contract, or, leave the target interface legs open
    if target_neighbor is None:
        return _labeled_einsum(operands)
    return _labeled_einsum(operands, output_labels=list(virtual_labels_by_neighbor[target_neighbor]))


def _compute_site_rdm_diagonal(tns: TreeTNS, site: Site, aa_env_by_neighbor: dict[Site, Array]) -> Array:
    """Returns the diagonal of the reduced density matrix for 'site' without forming the d x d matrix."""
    operands, _, phys_label, _ = _build_aa_site_operands(tns, site, aa_env_by_neighbor, target_neighbor=None, contract_phys=True)
    return _labeled_einsum(operands, output_labels=[phys_label])


def _compute_site_rdm(tns: TreeTNS, site: Site, aa_env_by_neighbor: dict[Site, Array]) -> Array:
    """Returns the reduced density matrix for 'site'."""
    operands, _, phys_out_label, phys_in_label = _build_aa_site_operands(tns, site, aa_env_by_neighbor, target_neighbor=None)
    return _labeled_einsum(operands, output_labels=[phys_in_label, phys_out_label])
