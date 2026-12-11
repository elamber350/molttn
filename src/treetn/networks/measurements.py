from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

from ..backend import Array, ResolvedBackendName, array_module, array_to_backend
from ._contractions import _compute_aa_child_envs, _compute_aa_env_toward_neighbor, _compute_aoa, _compute_site_rdm, _compute_site_rdm_diagonal
from .environments import _env_by_neighbor_for_site
from .tensor_product_trees import TreeTNS
from .topology import Site


@dataclass(frozen=True)
class SiteOp:
    """Physical operator mapped to a site.

    'matrix' stores the operator's matrix representation, or the diagonal (1-D) of a diagonal operator, which is measured from the RDM diagonal in O(d).
    'matrix_factory(dim)' defines that matrix at every dimension.
    'normalize_expect_vals' divides its EVs by the state's squared norm.
    'project_onto=(site, index)' measures on the state projected onto basis state 'index' of 'site'.
    """

    label: str
    site: Site
    matrix: Array
    matrix_factory: Callable[[int], Array] | None = None
    normalize_expect_vals: bool = False
    project_onto: tuple[Site, int] | None = None


def _resolve_site_ops(site_ops: Sequence[SiteOp], backend: ResolvedBackendName, phys_dim_by_site: Mapping[Site, int]) -> tuple[SiteOp, ...]:
    """Build dimension-dependent matrices and move them to the selected backend."""
    operators: list[SiteOp] = []
    for site_op in site_ops:
        if site_op.site not in phys_dim_by_site:
            raise ValueError(f"SiteOp site {site_op.site!r} not in the tree topology.")
        operator = site_op.matrix_factory(phys_dim_by_site[site_op.site]) if site_op.matrix_factory is not None else site_op.matrix
        operators.append(replace(site_op, matrix=array_to_backend(operator, backend)))
    return tuple(operators)


def _project_basis_state(tns: TreeTNS, site: Site, index: int) -> TreeTNS:
    """Return a copy of 'tns' with the physical index of 'site' projected onto 'index'."""
    tensor = tns.site_tensors[site]
    projected = tensor * 0
    projected[..., index] = tensor[..., index]
    return TreeTNS(topology=tns.topology, site_tensors={**tns.site_tensors, site: projected})


def compute_site_op_expect_vals(tns: TreeTNS, site_ops: Sequence[SiteOp]) -> dict[str, complex]:
    """Compute <psi|O[site]|psi> for each provided local operator "O[site]".

    Flow:
        Traverse the tree from root downward, carrying the parent-side env and updating during descent.
            - If every operator at the incident site is diagonal (1-D), compute and reuse the RDM diagonal.
            - Else if only one operator is requested at the incident site, compute the contraction directly.
            - Otherwise compute and reuse the one-site reduced density matrix.
    """
    if not site_ops:
        return {}

    # One measurement pass per distinct projection
    site_ops_by_project_onto: dict[tuple[Site, int] | None, list[SiteOp]] = {}
    for site_op in site_ops:
        site_ops_by_project_onto.setdefault(site_op.project_onto, []).append(site_op)
    if set(site_ops_by_project_onto) != {None}:
        vals: dict[str, complex] = {}
        for project_onto, ops in site_ops_by_project_onto.items():
            state = tns if project_onto is None else _project_basis_state(tns, *project_onto)
            vals |= compute_site_op_expect_vals(state, [replace(op, project_onto=None) for op in ops])
        return {site_op.label: vals[site_op.label] for site_op in site_ops}

    aa_child_env_by_site = _compute_aa_child_envs(tns)
    norm_squared = float(aa_child_env_by_site[tns.topology.root].real.item())
    if any(site_op.normalize_expect_vals for site_op in site_ops) and norm_squared <= 0:
        raise ValueError("Normalized measurements require a nonzero state.")

    site_ops_by_site: dict[Site, list[SiteOp]] = {}
    for site_op in site_ops:
        # Before calling append (list operation), we set default value for Site key to an empty list
        site_ops_by_site.setdefault(site_op.site, []).append(site_op)

    expect_val_by_label: dict[str, complex] = {}

    def visit(site: Site, aa_parent_env_of_site: Array) -> None:
        """Recursive tree traversal while carrying parent-side env."""
        aa_env_by_neighbor = _env_by_neighbor_for_site(tns.topology, site, aa_parent_env_of_site, aa_child_env_by_site)
        site_ops_at_site = site_ops_by_site.get(site, ())
        if site_ops_at_site and all(site_op.matrix.ndim == 1 for site_op in site_ops_at_site):
            populations = _compute_site_rdm_diagonal(tns, site, aa_env_by_neighbor)
            xp = array_module(populations)
            for site_op in site_ops_at_site:
                expect_val_by_label[site_op.label] = complex(xp.dot(populations, xp.asarray(site_op.matrix)).item())
        elif len(site_ops_at_site) == 1:
            site_op = site_ops_at_site[0]
            val = _compute_aoa(tns, site_op.site, site_op.matrix, aa_env_by_neighbor, target_neighbor=None)
            expect_val_by_label[site_op.label] = complex(val.item())
        elif site_ops_at_site:
            rdm = _compute_site_rdm(tns, site, aa_env_by_neighbor)
            xp = array_module(rdm)
            for site_op in site_ops_at_site:
                matrix = xp.asarray(site_op.matrix)
                val = xp.dot(xp.diagonal(rdm), matrix) if matrix.ndim == 1 else xp.einsum("IO,OI", rdm, matrix, optimize=True)
                expect_val_by_label[site_op.label] = complex(val.item())

        for child in tns.topology.children_of(site):
            aa_env_by_neighbor_for_child = _env_by_neighbor_for_site(tns.topology, site, aa_parent_env_of_site, aa_child_env_by_site, target_neighbor=child)
            aa_parent_env_for_child = _compute_aa_env_toward_neighbor(tns, site, child, aa_env_by_neighbor_for_child)
            visit(child, aa_parent_env_for_child)

    root = tns.topology.root
    xp = array_module(tns.site_tensors[root])
    visit(root, xp.ones((1, 1), dtype=xp.complex128))

    return {site_op.label: expect_val_by_label[site_op.label] / (norm_squared if site_op.normalize_expect_vals else 1.0) for site_op in site_ops}


__all__ = ["SiteOp", "compute_site_op_expect_vals"]
