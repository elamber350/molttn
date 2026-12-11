from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from itertools import combinations

import numpy as np

from chain_mapping.chain_coeffs.coefficients import Bath, ChainCoeffs
from treetn.networks import BandedTensor, SiteOp, TreeTNO, TreeTNS
from treetn.networks.topology import Site, TreeTopology

from ..bath_chains import obb as obb_mod
from ..bath_chains.branch import ChainBranch, bath_site
from ..bath_chains.operators import bosonic_nonvacuum_projector_diagonal, build_fock_site_ops
from ..bath_chains.tno import bosonic_op_basis, build_additive_root, build_additive_router, chain_entry_slots, chain_site_cores, chain_site_tensor
from .config import TTNConfig
from .system import ElectronicSystem

SYS_SITE: Site = "system"
_ROUTER_PREFIX = "router_"


def router_site(name: str) -> str:
    return f"{_ROUTER_PREFIX}{name}"


def is_router_site(site: str) -> bool:
    return site.startswith(_ROUTER_PREFIX)


@dataclass(frozen=True)
class LVCNetwork:
    """Tree layout resolved once for one system, bath and tree configuration.

    'branches' hold each chain's truncated coefficients, attachment site and dimensions.
    'router_chi_by_site' gives the requested bond dimension above each router.
    'topology' gives the child order of the system root, routers and any OBB backbones.
    'obb_layout' is set when any chain site is split into an optimized boson basis.
    """

    system: ElectronicSystem
    branches: tuple[ChainBranch, ...]
    router_chi_by_site: dict[Site, int]
    topology: TreeTopology
    obb_layout: obb_mod.OBBLayout | None = None


def elec_source_operators(system: ElectronicSystem) -> dict[str, np.ndarray]:
    """Return state projectors for tuning coordinates and real symmetric operators for couplings."""
    basis = np.eye(len(system.states) + 1, dtype=np.complex128)
    operators = [np.outer(basis[i], basis[i]) for i in range(1, len(system.states) + 1)]
    operators.extend(np.outer(basis[i + 1], basis[j + 1]) + np.outer(basis[j + 1], basis[i + 1]) for i, j in system.coupling_pairs)
    return dict(zip(system.coords, operators, strict=True))


def build_elec_ham(system: ElectronicSystem) -> np.ndarray:
    """Electronic Hamiltonian in the configured rotating frame; ground energy is zero."""
    operators = elec_source_operators(system)
    weights = (*[energy - system.frame_energy for energy in system.energies], *system.couplings)
    return sum(weight * operators[coord] for coord, weight in zip(system.coords, weights, strict=True))


def build_pulse_blocks(network: LVCNetwork) -> dict[Site, tuple[tuple[int, ...], np.ndarray, np.ndarray]]:
    """Return the root TNO index of the electronic block, the static block and the lowering dipole operator, for the pulse hooks."""
    system = network.system
    lowering = np.zeros((len(system.dipoles) + 1,) * 2, dtype=np.complex128)
    lowering[0, 1:] = system.dipoles
    idx = (0,) * (1 + len(network.topology.children_of(SYS_SITE)))
    return {SYS_SITE: (idx, build_elec_ham(system), lowering)}


def _branch(coeffs: ChainCoeffs, parent: Site, *, ttn_config: TTNConfig) -> ChainBranch:
    """Resolve chain length, physical dimensions and TNS bond prof."""
    anchor = coeffs.anchor
    length = ttn_config.chain_max_len(anchor, len(coeffs.ose_prof))
    return ChainBranch(coeffs, parent, fock_dims=ttn_config.fock_dims(anchor, length), chi_dims=tuple(ttn_config.chi_prof(anchor).dims(length)))


def resolve_network(system: ElectronicSystem, bath: Bath, *, ttn_config: TTNConfig) -> LVCNetwork:
    """Validate the bath and configuration against the system and resolve the router tree and optional OBB split, omitting empty routers."""
    unknown = {source for chain in bath.chains for source in chain.sources} - set(system.coords)
    if unknown:
        raise ValueError(f"Bath coordinates {sorted(unknown)} are not {system.name} coordinates.")
    ttn_config.validate(system)
    layout = ttn_config.router_layout
    chains = sorted(bath.chains, key=lambda coeffs: system.coords.index(coeffs.anchor))
    entry_sites = {coeffs.anchor: bath_site(coeffs.anchor, 0) for coeffs in chains}
    routed = layout.router_of_coord()
    root_members = [site for anchor, site in entry_sites.items() if anchor not in routed]
    sys_router_children: dict[Site, tuple[Site, ...]] = {}
    router_chi_by_site: dict[Site, int] = {}

    def resolve(name: str, subtree, inherited_chi: int) -> Site | None:
        site = router_site(name)
        chi = ttn_config.router_chi_by_router.get(name, inherited_chi)
        members = []
        for child in subtree:
            if isinstance(child, Mapping):
                nested = [resolve(name, sub, chi) for name, sub in child.items()]
                members.extend(member for member in nested if member is not None)
            elif child in entry_sites:
                members.append(entry_sites[child])
        if not members:
            return None
        sys_router_children[site] = tuple(members)
        router_chi_by_site[site] = chi
        return site

    top = [resolve(name, subtree, ttn_config.router_chi_by_router.get("*")) for name, subtree in layout.tree.items()]
    sys_router_children[SYS_SITE] = tuple(site for site in top if site is not None) + tuple(root_members)
    parent_by_child = {child: parent for parent, members in sys_router_children.items() for child in members}
    branches = tuple(_branch(coeffs, parent_by_child[entry_sites[coeffs.anchor]], ttn_config=ttn_config) for coeffs in chains)

    sites = list(sys_router_children)
    bonds = [(parent, child) for parent, members in sys_router_children.items() for child in members]
    for branch in branches:
        sites.extend(branch.sites)
        bonds.extend(branch.bonds()[1:])
    topology = TreeTopology.from_bonds(sites=sites, bonds=bonds, root=SYS_SITE, child_order_by_site=sys_router_children)
    obb_dim_by_leaf = {site: dim for branch in branches for site, dim in ttn_config.obb_dim_by_site(branch.anchor, branch.sites).items()}
    obb_layout = None
    if obb_dim_by_leaf:
        obb_layout = obb_mod.OBBLayout(topology=obb_mod.split_topology(topology, tuple(obb_dim_by_leaf)), obb_dim_by_leaf=obb_dim_by_leaf)
        topology = obb_layout.topology
    return LVCNetwork(system=system, branches=branches, router_chi_by_site=router_chi_by_site, topology=topology, obb_layout=obb_layout)


def bath_tno_cores(network: LVCNetwork) -> dict[Site, np.ndarray]:
    """Map resolved bath sites to their Fock-dimension-independent TNO cores (see bath_chains.tno.chain_site_tensor)."""
    cores_by_site = {}
    for branch in network.branches:
        coeffs = branch.coeffs
        cores_by_site.update(zip(branch.sites, chain_site_cores(ose_prof=coeffs.ose_prof, nnc_prof=coeffs.nnc_prof, lrc_profs=coeffs.lrc_profs), strict=True))
    return cores_by_site


def bath_tno_factories(network: LVCNetwork) -> dict[Site, Callable[[int], BandedTensor]]:
    """Map each bath site to a factory building its local TNO tensor at a given Fock dimension."""
    obb_leaves = set(network.obb_layout.leaf_sites) if network.obb_layout is not None else set()
    return {site: (bosonic_op_basis if site in obb_leaves else partial(chain_site_tensor, core)) for site, core in bath_tno_cores(network).items()}


def build_tno(network: LVCNetwork, *, phys_dim_by_site: Mapping[Site, int] | None = None) -> TreeTNO:
    """Build dynamically sized tensors using the supplied channel lists verbatim, including any OBB splits."""
    topology = network.topology
    obb_leaves = set(network.obb_layout.leaf_sites) if network.obb_layout is not None else set()
    tensors = {}
    slots_by_site = {}
    cores_by_site = bath_tno_cores(network)
    for branch in network.branches:
        for site, initial_dim in zip(branch.sites, branch.fock_dims, strict=True):
            dim = initial_dim if phys_dim_by_site is None else phys_dim_by_site[site]
            if site in obb_leaves:
                tensors[obb_mod.backbone_site(site)] = obb_mod.backbone_tno_tensor(cores_by_site[site])
                tensors[site] = bosonic_op_basis(dim)
            else:
                tensors[site] = chain_site_tensor(cores_by_site[site], dim)
        entry = obb_mod.backbone_site(branch.sites[0]) if branch.sites[0] in obb_leaves else branch.sites[0]
        slots_by_site[entry] = chain_entry_slots(branch.anchor, branch.coeffs.lrc_coords, branch.coeffs.nnc_prof[0])

    for router in topology.children_first_sites():
        if is_router_site(router):
            children = [slots_by_site[child] for child in topology.children_of(router)]
            tensors[router], slots_by_site[router] = build_additive_router(children, source_order=network.system.coords)
    tensors[SYS_SITE] = build_additive_root(
        [slots_by_site[child] for child in topology.children_of(SYS_SITE)],
        local_ham=build_elec_ham(network.system),
        source_ops=elec_source_operators(network.system),
    )
    return TreeTNO(topology=topology, site_tensors=tensors)


def build_initial_tns(network: LVCNetwork, *, phys_dim_by_site: Mapping[Site, int] | None = None, driven: bool = False) -> TreeTNS:
    """Bath vacuum with supplied or configured dimensions; pure S0 when 'driven', else unit-norm S0 plus dipole-weighted excited branches."""
    if driven:
        elec = np.zeros(len(network.system.dipoles) + 1, dtype=np.complex128)
        elec[0] = 1.0
    else:
        elec = np.asarray((1.0, *network.system.dipoles), dtype=np.complex128)
        dipole_norm = np.linalg.norm(elec[1:])
        if dipole_norm == 0:
            raise ValueError("Cannot prepare an absorption doorway with zero dipoles.")
        elec[1:] /= dipole_norm
    states = {SYS_SITE: elec}
    states.update({site: np.ones(1, dtype=np.complex128) for site in network.topology.sites if is_router_site(site) or obb_mod.is_backbone_site(site)})
    for branch in network.branches:
        for site, fock_dim in zip(branch.sites, branch.fock_dims, strict=True):
            states[site] = np.zeros(fock_dim if phys_dim_by_site is None else phys_dim_by_site[site], dtype=np.complex128)
            states[site][0] = 1.0
    return TreeTNS.from_product_state(network.topology, states)


def build_requested_chi(network: LVCNetwork) -> dict[tuple[Site, Site], int]:
    topology = network.topology
    dimensions = {(topology.parent_of(site), site): chi for site, chi in network.router_chi_by_site.items()}
    for branch in network.branches:
        dimensions.update(branch.requested_chi_by_bond())
    if network.obb_layout is not None:
        dimensions = obb_mod.split_requested_chi(dimensions, network.obb_layout)
    return dimensions


def build_site_ops(network: LVCNetwork, *, fock_edge_offset: int) -> tuple[SiteOp, ...]:
    """Dipole correlation, population, coherence and bath-occupation operators."""
    system = network.system
    dim = len(system.states) + 1
    basis = np.eye(dim)
    dipoles = [weight * np.outer(basis[0], basis[i]) for i, weight in enumerate(system.dipoles, start=1)]
    operators = [SiteOp(label="dcf", site=SYS_SITE, matrix=sum(dipoles))]
    operators.extend(SiteOp(label=f"dcf_{state}", site=SYS_SITE, matrix=op) for state, op in zip(system.states, dipoles, strict=True))
    labels = system.population_labels
    operators.extend(SiteOp(label=labels[i], site=SYS_SITE, matrix=np.outer(basis[i], basis[i])) for i in range(dim))
    operators.extend(SiteOp(label=f"{labels[i]}{labels[j]}", site=SYS_SITE, matrix=np.outer(basis[i], basis[j])) for i, j in combinations(range(dim), 2))
    for branch in network.branches:
        operators.extend(build_fock_site_ops(branch, fock_edge_offset=fock_edge_offset))
    # Joint p(n > 0, S0) on the first three sites of each chain; exact value is 0 since S0 couples to no chain. Divide by s0 for the S0-branch leak.
    for branch in network.branches:
        operators.extend(
            SiteOp(
                label=f"s0_leak_{site}", site=site, matrix=bosonic_nonvacuum_projector_diagonal(fock_dim), matrix_factory=bosonic_nonvacuum_projector_diagonal, project_onto=(SYS_SITE, 0)
            )
            for site, fock_dim in zip(branch.sites[:3], branch.fock_dims[:3], strict=True)
        )
    return tuple(operators)
