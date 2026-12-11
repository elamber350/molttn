from pathlib import Path

import numpy as np

from treetn import (
    SiteOp,
    TreeTNO,
    TreeTNS,
    TreeTopology,
    concatenate_evolution_runs,
    embed_chi,
    evolve,
    load_evolution_run,
    save_evolution_run,
)
from molecular_systems.bath_chains.tno import chain_site_cores, chain_site_tensor

"""
Pedagogical 3LS monomer absorption.

Tree topology considered:

sys
|-- s1_0 -- s1_1 -- s1_2
|-- s2_0 -- s2_1 -- s2_2
`--  c_0 --  c_1 --  c_2

"""

# Topology
root = "sys"

chain_length_1, chain_length_2, chain_length_c = 3, 3, 3
s1_sites = [f"s1_{idx}" for idx in range(chain_length_1)]
s2_sites = [f"s2_{idx}" for idx in range(chain_length_2)]
c_sites = [f"c_{idx}" for idx in range(chain_length_c)]
chain_sites = s1_sites + s2_sites + c_sites

bonds = tuple(("sys", chain[idx]) if idx == 0 else (chain[idx-1], chain[idx]) for idx in range(len(s1_sites)) for chain in (s1_sites, s2_sites, c_sites))

sites = {site for bond in bonds for site in bond}
topology = TreeTopology.from_bonds(sites=sites, bonds=bonds, root="sys", child_order_by_site=None)

# TreeTNS
elec_dim = 3
fock_dim = 2

# Explicit construction: write every bond-dimension-one tensor by hand
sys_tensor_preembed = np.zeros((1, 1, 1, 1, elec_dim), dtype=np.complex128)

mu1, mu2 = 0.50, 2.20
elec_state = np.array([1, mu1, mu2], dtype=np.complex128)
elec_state /= np.linalg.norm(elec_state)
sys_tensor_preembed[0, 0, 0, 0, :] = elec_state

# Add the virtual axes
vacuum_state = np.zeros(fock_dim, dtype=np.complex128)
vacuum_state[0] = 1.0
state_by_site = {"sys": elec_state}
for sites in (s1_sites, s2_sites, c_sites):
    state_by_site.update({site: vacuum_state for site in sites})

tns_preembed = TreeTNS.from_product_state(topology, state_by_site)

# Bond dimension embedding
chi_by_bond = {x: 4 for x in bonds}
tns = embed_chi(tns_preembed, requested_chi_by_bond=chi_by_bond)

# TreeTNO
# Electronic operators in the basis (S0, S1, S2).
p1 = np.diag([0, 1, 0]).astype(np.complex128)
p2 = np.diag([0, 0, 1]).astype(np.complex128)
x12 = np.zeros((elec_dim, elec_dim), dtype=np.complex128)
x12[1, 2] = x12[2, 1] = 1.0
elec_ident = np.eye(elec_dim, dtype=np.complex128)
elec_ham = (3.1 / 27.2114) * p1 + (3.2 / 27.2114) * p2 + 1e-5 * x12

# Chain params (needed by the system-chain couplings below).
e = np.asarray([1e-5, 1.2e-5, 1.1e-5])
t = np.asarray([1e-5, 5e-6, 6e-6])
gamma = np.asarray([1e-5, 1.2e-5, 1.1e-5])

sys_tno = np.zeros((1, 4, 4, 3, 3, 3), dtype=np.complex128)

sys_tno[0, 0, 0, 0] = elec_ham

# S1 chain axis
sys_tno[0, 1, 0, 0] = t[0] * p1
sys_tno[0, 2, 0, 0] = p2
sys_tno[0, 3, 0, 0] = elec_ident

# S2 chain axis
sys_tno[0, 0, 1, 0] = t[0] * p2
sys_tno[0, 0, 2, 0] = p1
sys_tno[0, 0, 3, 0] = elec_ident

# S1-S2 coup chain axis
sys_tno[0, 0, 0, 1] = t[0] * x12
sys_tno[0, 0, 0, 2] = elec_ident

chain_1_site_tensors = [chain_site_tensor(c, fock_dim) for c in chain_site_cores(ose_prof=e, nnc_prof=t, lrc_profs=(gamma,))]
chain_2_site_tensors = [chain_site_tensor(c, fock_dim) for c in chain_site_cores(ose_prof=e, nnc_prof=t, lrc_profs=(gamma,))]
chain_c_site_tensors = [chain_site_tensor(c, fock_dim) for c in chain_site_cores(ose_prof=e, nnc_prof=t)]

tno_tensors_by_site = {"sys": sys_tno}
tno_tensors_by_site.update(dict(zip(s1_sites, chain_1_site_tensors)))
tno_tensors_by_site.update(dict(zip(s2_sites, chain_2_site_tensors)))
tno_tensors_by_site.update(dict(zip(c_sites, chain_c_site_tensors)))

tno = TreeTNO(topology, tno_tensors_by_site)

# Site operators
from molecular_systems.bath_chains import bosonic_number_diagonal

site_ops = [SiteOp(label=f"fock_occ_{site}", site=site, matrix=bosonic_number_diagonal(fock_dim)) for site in chain_sites]

initial_evolve_times = range(0, 3)
continuation_evolve_times = range(2, 5)

# Schmidt records
initial_schmidt_times = [1.0]
continuation_schmidt_times = [3.0]

# EvolutionRun: latest_tns, tno, times, measurements_by_label, schmidt_hist, metadata
initial_run = evolve(
    tns,
    tno,
    evolve_times=initial_evolve_times,
    site_ops=site_ops,
    schmidt_times=initial_schmidt_times,
    backend="numpy",
)

path = Path("results.h5")
path.unlink(missing_ok=True)

initial_metadata = {"requested_evolve_times": initial_evolve_times, "requested_schmidt_times": initial_schmidt_times}
save_evolution_run(initial_run, path, metadata=initial_metadata)

loaded_run = load_evolution_run(path)

# print(np.array_equal(loaded_run.latest_tns.site_tensors['c_0'], initial_run.latest_tns.site_tensors['c_0']))

continuation_run = evolve(
    loaded_run.latest_tns,
    loaded_run.tno,
    evolve_times=continuation_evolve_times,
    site_ops=site_ops,
    schmidt_times=continuation_schmidt_times,
    backend="numpy",
)

complete_run = concatenate_evolution_runs(loaded_run, continuation_run)
complete_metadata = {
    "requested_evolve_times": [*initial_evolve_times, *continuation_evolve_times[1:]],  # remove duplicate shared time
    "requested_schmidt_times": initial_schmidt_times + continuation_schmidt_times,
}
save_evolution_run(complete_run, path, metadata=complete_metadata)

schmidt_times, schmidt_coeffs = complete_run.schmidt_hist
