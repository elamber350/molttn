# Tree tensor-network reference

[Back to README](../README.md)

## Tensor axis conventions

- TreeTNS site tensor axes: `[parent_bond, child_bond_0, ..., child_bond_z-1, physical]`
  - root parent bond has dimension `1`
- TreeTNO site tensor axes: `[parent_bond, child_bond_0, ..., child_bond_z-1, physical_out, physical_in]`
  - root parent TNO bond has dimension `1`

Child axis order must match the topology child ordering.

## Minimal CPU example

```python
import numpy as np

from treetn import TreeTNO, TreeTNS, TreeTopology, evolve

topology = TreeTopology.from_bonds(
    sites=("root", "leaf"), bonds=(("root", "leaf"),), root="root",
)
# Initial state |0⟩ ⊗ |0⟩; Hamiltonian X ⊗ I.
zero = np.array([1.0, 0.0], dtype=complex)
x = np.array([[0.0, 1.0], [1.0, 0.0]])
tns = TreeTNS(topology=topology, site_tensors={
    "root": zero.reshape(1, 1, 2),
    "leaf": zero.reshape(1, 2),
})
tno = TreeTNO(topology=topology, site_tensors={
    "root": x.reshape(1, 1, 2, 2),
    "leaf": np.eye(2).reshape(1, 2, 2),
})
run = evolve(
    tns, tno, evolve_times=np.linspace(0.0, 1.0, 11),
    site_ops=(), backend="numpy",
)
print(run.measurements_by_label["norm"])
```

## Bond dimensions and topology plots

`embed_chi` grows virtual bonds to at least their cut-based embedded dimensions.
For a bond, the embedded dimension cannot exceed the smaller Hilbert space on the two sides of that cut, so the effective embedded size is `min(requested_chi, dim_left, dim_right)`.
Large requested dimensions are therefore limited on bonds near leaves or any other cut with a small complementary subspace.
Existing larger bond dimensions are preserved.

```python
from treetn import embed_chi

tns = embed_chi(tns, requested_chi_by_bond={("root", "leaf"): 2})
```

To save the tree topology as a PNG, install the `visualize` extra and call:

```python
from treetn.networks import plot_tree

plot_tree(topology, "tree.png", labels={"root": "System"}, title="Tree topology")
```

## HDF5 evolution runs

```python
from treetn import load_evolution_run, save_evolution_run

save_evolution_run(run, "run.h5")
loaded_run = load_evolution_run("run.h5")
```

This round-trips the fixed TNO, final TNS, times, labelled measurements, Schmidt history, and optional metadata.
Every saved evolution run is resumable.
Normalized Schmidt coefficients are stored under `evolution/data/schmidt_coeffs`; squared coefficients use the name `schmidt_coeffs_sq` in code.

The tree API uses `TreeTNS` (tree tensor network state) and `TreeTNO` (tree tensor network operator), with `evolve(tns, tno)` and `EvolutionRun.latest_tns`/`.tno`.

## CPU and GPU backends

Evolution entry points accept `backend="auto"`, `"numpy"`, or `"cupy"`.
These names identify the array library; `"numpy"` runs on the CPU and `"cupy"` uses CUDA.
The default, `"auto"`, selects CuPy when a usable CUDA device is available and otherwise emits `BackendFallbackWarning` once before using NumPy.
Explicit `"cupy"` fails if CuPy/CUDA is unavailable; failures after propagation starts aren't silently retried with NumPy.

`evolve` automatically records `run.measurements_by_label["energy"]` = ⟨ψ|H|ψ⟩ and `["norm"]` = √⟨ψ|ψ⟩ at the initial time and after every step.
With `normalize_after_step=True`, the recorded norm is measured after normalization.

## Time-dependent Hamiltonians

The core `evolve` function also accepts a model-independent `update_tdep_ham(tno, time)` callback.
It updates an independent working TNO initially, at each step midpoint for propagation, and at each endpoint before energy measurements and checkpoints.
The callback must preserve topology and tensor shapes and use the working array backend.
It is called after any `adaptive_basis_hook` growth update.
Absolute times come from `evolve_times`; resumed core runs must resupply their callback.
Hamiltonian environments are rebuilt after each update.

## Internal layers

Dependencies flow from `dynamics` to `algorithms` to `networks` to `backend`; each layer can also import lower layers directly.
`networks` owns states, operators, measurements, decompositions, environments and effective Hamiltonians.
`algorithms.tree1tdvp.sweep` owns the single-site TDVP sweep and reports bond tensors through an optional `on_bond_return(site, tensor)` callback while each tensor holds the orthogonality center.
`dynamics` owns time grids, sampling, history recording, callbacks and evolution serialization.

The local propagator uses a truncated Taylor series with defaults `tol=1e-12` and `max_terms=1000`.
