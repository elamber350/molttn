from collections.abc import Callable

from ..backend import Array, array_module
from ..networks import TreeTNO, TreeTNS
from ..networks._tensor_ops import _contract_matrix_into_axis, _qr_tensor
from ..networks.effective_hams import _make_bond_effective_ham, _make_site_effective_ham
from ..networks.environments import _compute_awa_child_env_for_site, _compute_awa_child_envs, _compute_awa_parent_env_for_child
from ..networks.topology import Site
from ._propagation import _apply_exp_operator


def sweep(
    tns: TreeTNS,
    tno: TreeTNO,
    dt: complex,
    *,
    awa_child_env_by_site: dict[Site, Array] | None = None,
    on_bond_return: Callable[[Site, Array], None] | None = None,
    term_counts: dict[tuple[Site, str], int] | None = None,
) -> tuple[TreeTNS, dict[Site, Array]]:
    """Perform one symmetric single-site TDVP sweep in place.

    Missing environments are computed after canonicalizing the state.
    on_bond_return(site, tensor) is called for each non-root site while it holds the orthogonality center, before the reverse QR split.
    Subtrees whose site tensors all have one element are skipped with their envs kept; on_bond_return gets their single-coefficient tensors as is
    term_counts, kept across sweeps, records the Taylor terms each exponential needed so the next sweep checks convergence once (see _apply_exp_operator).

    Returns the updated state and operator environments.
    """
    topology = tns.topology
    if awa_child_env_by_site is None:
        tns.canonicalize()
        awa_child_env_by_site = _compute_awa_child_envs(tns, tno)

    # Microoptimization: if the subtree of a spans a 1D space, its bond and site steps apply exp(±i E dt/2) phases with the same E which cancel so they can be skipped
    frozen: set[Site] = set()
    for site in topology.children_first_sites():
        if tns.site_tensors[site].size == 1 and all(child in frozen for child in topology.children_of(site)):
            frozen.add(site)

    def visit(site: Site, awa_parent_env_of_site: Array) -> None:
        h_eff = _make_site_effective_ham(topology, tno, site, awa_parent_env_of_site, awa_child_env_by_site)
        tns.site_tensors[site] = _apply_exp_operator(h_eff, tns.site_tensors[site], -1j * dt / 2.0, term_counts=term_counts, key=(site, "site_first"))

        for child in topology.children_of(site):
            # Assuming there's no on_bond_return callback, skip having to evolve the child sites in the 1D subtree
            if child in frozen:
                if on_bond_return is not None:
                    for frozen_site in topology.subtree_parents_first_sites(child)[::-1]:
                        on_bond_return(frozen_site, tns.site_tensors[frozen_site])
                continue

            child_axis = topology.child_axis_index(site, child)
            q_parent, c_forward = _qr_tensor(tns.site_tensors[site], child_axis)
            tns.site_tensors[site] = q_parent

            parent_env_for_child = _compute_awa_parent_env_for_child(tns, tno, site, child, awa_parent_env_of_site, awa_child_env_by_site)
            k_eff = _make_bond_effective_ham(parent_env_for_child, awa_child_env_by_site[child])
            c_forward = _apply_exp_operator(k_eff, c_forward, +1j * dt / 2.0, term_counts=term_counts, key=(child, "bond_down"))

            tns.site_tensors[child] = _contract_matrix_into_axis(tns.site_tensors[child], c_forward, 0)
            visit(child, parent_env_for_child)

            if on_bond_return is not None:
                on_bond_return(child, tns.site_tensors[child])

            # Rather than using an LQ decomposition in the reverse sweep we reuse _qr_tensor.
            # The function returns the Q tensor in tensor axis convention and the transpose of L.
            # In _make_bond_effective_ham(), the child-side env is passed in for the parent env and vice-versa.
            # This updates L transpose itself.
            # Moreover, _contract_matrix_into_axis always contracts along the second axis, so L is never needed.

            q_child, c_reverse = _qr_tensor(tns.site_tensors[child], 0)
            tns.site_tensors[child] = q_child
            awa_child_env_by_site[child] = _compute_awa_child_env_for_site(tns, tno, child, awa_child_env_by_site)

            k_eff = _make_bond_effective_ham(awa_child_env_by_site[child], parent_env_for_child)
            c_reverse = _apply_exp_operator(k_eff, c_reverse, +1j * dt / 2.0, term_counts=term_counts, key=(child, "bond_up"))

            tns.site_tensors[site] = _contract_matrix_into_axis(tns.site_tensors[site], c_reverse, child_axis)

        tns.site_tensors[site] = _apply_exp_operator(h_eff, tns.site_tensors[site], -1j * dt / 2.0, term_counts=term_counts, key=(site, "site_second"))

    root = topology.root
    xp = array_module(tns.site_tensors[root])
    visit(root, xp.ones((1, 1, 1), dtype=xp.complex128))
    awa_child_env_by_site[root] = _compute_awa_child_env_for_site(tns, tno, root, awa_child_env_by_site)
    return tns, awa_child_env_by_site
