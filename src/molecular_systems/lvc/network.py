from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from chain_mapping.chain_coeffs.coefficients import Bath, ChainCoeffs
from treetn.networks import SiteOp, TreeTNO, TreeTNS
from treetn.networks.topology import Site, TreeTopology

from ..bath_chains.layout import ChainBranch, bath_site, is_router_site, router_site
from ..bath_chains.mpo_tensors import chain_mpo_factories
from ..bath_chains.observables import build_fock_site_ops
from ..bath_chains.operators import bosonic_nonvacuum_projector
from ..bath_chains.routing import build_additive_root, build_additive_router, chain_entry_slots
from .config import TTNConfig
from .system import ElectronicSystem

SYS_SITE: Site = "system"


@dataclass(frozen=True)
class LVCNetwork:
    """Tree layout resolved once for one system, bath and tree configuration.

    'branches' hold each chain's truncated coefficients, attachment site and dimensions.
    'router_chi_by_site' gives the requested bond dimension above each router.
    'topology' gives the child order of the system root and routers.
    """

    system: ElectronicSystem
    branches: tuple[ChainBranch, ...]
    router_chi_by_site: dict[Site, int]
    topology: TreeTopology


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
    length = ttn_config.chain_max_len_by_coord.get(anchor, len(coeffs.ose_prof))
    return ChainBranch(
        coeffs,
        parent,
        fock_dims=ttn_config.fock_dims(anchor, length),
        chi_dims=tuple(ttn_config.chi_prof_by_coord.get(anchor, ttn_config.chi_prof).dims(length)),
    )


def resolve_network(system: ElectronicSystem, bath: Bath, *, ttn_config: TTNConfig) -> LVCNetwork:
    """Validate the bath and configuration against the system and resolve the declared router tree, omitting empty routers."""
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

    top = [resolve(name, subtree, ttn_config.router_chi) for name, subtree in layout.tree.items()]
    sys_router_children[SYS_SITE] = tuple(site for site in top if site is not None) + tuple(root_members)
    parent_by_child = {child: parent for parent, members in sys_router_children.items() for child in members}
    branches = tuple(_branch(coeffs, parent_by_child[entry_sites[coeffs.anchor]], ttn_config=ttn_config) for coeffs in chains)

    sites = list(sys_router_children)
    bonds = [(parent, child) for parent, members in sys_router_children.items() for child in members]
    for branch in branches:
        sites.extend(branch.sites)
        bonds.extend(branch.bonds()[1:])
    topology = TreeTopology.from_bonds(sites=sites, bonds=bonds, root=SYS_SITE, child_order_by_site=sys_router_children)
    return LVCNetwork(system=system, branches=branches, router_chi_by_site=router_chi_by_site, topology=topology)


def bath_mpo_factories(network: LVCNetwork) -> dict[Site, Callable[[int], np.ndarray]]:
    """Map resolved bath sites to dimension-dependent Hamiltonian tensor builders."""
    factories = {}
    for branch in network.branches:
        coeffs = branch.coeffs
        factories.update(zip(branch.sites, chain_mpo_factories(ose_prof=coeffs.ose_prof, nnc_prof=coeffs.nnc_prof, lrc_profs=coeffs.lrc_profs), strict=True))
    return factories


def build_tno(network: LVCNetwork, *, phys_dim_by_site: Mapping[Site, int] | None = None) -> TreeTNO:
    """Build dynamically sized tensors using the supplied channel lists verbatim."""
    topology = network.topology
    tensors = {}
    slots_by_site = {}
    factories = bath_mpo_factories(network)
    for branch in network.branches:
        for site, initial_dim in zip(branch.sites, branch.fock_dims, strict=True):
            dim = initial_dim if phys_dim_by_site is None else phys_dim_by_site[site]
            tensors[site] = factories[site](dim)
        slots_by_site[branch.sites[0]] = chain_entry_slots(branch.anchor, branch.coeffs.lrc_coords, branch.coeffs.nnc_prof[0])

    for router in topology.postorder_sites():
        if is_router_site(router):
            children = [slots_by_site[child] for child in topology.children_of(router)]
            tensors[router], slots_by_site[router] = build_additive_router(children, source_order=network.system.coords)
    tensors[SYS_SITE] = build_additive_root(
        [slots_by_site[child] for child in topology.children_of(SYS_SITE)],
        local_ham=build_elec_ham(network.system),
        source_ops=elec_source_operators(network.system),
    )
    return TreeTNO(topology=topology, site_tensors=tensors)


def build_initial_tns(network: LVCNetwork, *, phys_dim_by_site: Mapping[Site, int] | None = None) -> TreeTNS:
    """Bath vacuum with supplied or configured dimensions, unit-norm S0 and dipole-weighted excited branches."""
    elec = np.asarray((1.0, *network.system.dipoles), dtype=np.complex128)
    dipole_norm = np.linalg.norm(elec[1:])
    if dipole_norm == 0:
        raise ValueError("Cannot prepare an absorption doorway with zero dipoles.")
    elec[1:] /= dipole_norm
    states = {SYS_SITE: elec}
    states.update({router: np.ones(1, dtype=np.complex128) for router in network.topology.sites if is_router_site(router)})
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
            SiteOp(label=f"s0_leak_{site}", site=site, matrix=bosonic_nonvacuum_projector(fock_dim), matrix_factory=bosonic_nonvacuum_projector, project_onto=(SYS_SITE, 0))
            for site, fock_dim in zip(branch.sites[:3], branch.fock_dims[:3], strict=True)
        )
    return tuple(operators)
