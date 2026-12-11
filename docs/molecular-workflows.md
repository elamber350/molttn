# Molecular workflows

[Back to README](../README.md)

Each model keeps three scripts in `scripts/<model>/`: `sds/` writes the SD matrix, `bath/` maps it to chains ([chain mapping](chain-mapping.md)), and `aie/` runs absorption, imaginary-time relaxation and emission.
A new model needs only a new `ElectronicSystem` and, for a correlated bath, its correlation blocks.

## Building and running a model

```python
from chain_mapping import load_bath
from molecular_systems import ChainGrowth, ChiProfile, ElectronicSystem, FockGrowth, RouterLayout, TTNConfig, run_lvc_aie

system = ElectronicSystem(
    name="methylene_blue", states=("D1", "D2"),
    energies=(0.14837152039509222, 0.15712783413086184), couplings=(0.00019190622820434788,), dipoles=(0.49521456073613873, 2.1986185563837273),
)
temp_K = 300.0  # must match bath.hdf5
chain_sizing = load_bath("bath.hdf5", temp_K=temp_K).metadata["chain_sizing"]  # set by the bath script
ttn_config = TTNConfig(
    router_layout=RouterLayout(), router_chi_by_router={},
    chain_max_len_by_coord=chain_sizing["chain_max_len_by_coord"],
    fock_dim_prof_by_coord={"*": (5, 4)},
    chi_prof_by_coord={"*": ChiProfile(chi_max=5, chi_min=5, center=0.0, sharpness=3.0)},
    obb_len_by_coord={}, obb_dim_prof_by_coord={},  # no optimized boson basis
)
chain_growth = ChainGrowth(init_len=chain_sizing["init_len"], lrc_tail_tol=chain_sizing["lrc_tail_tol"], thresh=1e-8, offset=2, step=4)
fock_growth = FockGrowth(thresh=1e-12, offset=3, step=4)
results = run_lvc_aie(
    system, "bath.hdf5", ttn_config=ttn_config, temp_K=temp_K, chain_growth=chain_growth, fock_growth=fock_growth,
    evolve_times_by_mode={"absorption": range(0, 2001, 2), "emission": range(0, 2001, 2)}, output_dir="output",
)
```

`evolve_times_by_mode` selects the modes, run in the order `absorption`, `imaginary`, `emission`.
Times are in atomic units.
Saving and resuming are covered in the [README](../README.md#outputs-and-resuming).

## Electronic system

- State names contain only letters and digits; `S0`, `id` and `ham` are reserved.
- Energies are in Hartree and are shifted to the rotating frame of `energy_ref`, or of the mean excitation energy when `energy_ref` is omitted.
- `couplings` has one entry per pair of states, in the order of `system.coupling_pairs`: (1st, 2nd), (1st, 3rd), ..., (2nd, 3rd), ...; dipoles are in atomic units.
- Coordinates are each state's tuning coordinate `<state>`, then each coupling coordinate `<a>_<b>`. The bath must cover exactly these.

## Tree configuration

| `TTNConfig` field | Meaning |
| --- | --- |
| `router_layout` | Chains grouped under routers, e.g. `RouterLayout({"tuning": ("D1", "D2")})`; nested dicts declare nested routers; unlisted chains attach to the root |
| `router_chi_by_router` | Bond dimension above each router, else its nearest named ancestor's, else `"*"` |
| `chain_max_len_by_coord` | Maximum chain length; omitted coordinates use every coefficient |
| `fock_dim_prof_by_coord` | Initial Fock dimension along each chain |
| `chi_prof_by_coord` | Bond dimension along each chain, as a tapered `ChiProfile` |
| `obb_len_by_coord` | Number of leading sites per chain split into an optimized boson basis (OBB) |
| `obb_dim_prof_by_coord` | OBB dimension (optimized basis states kept) of the split sites: an int, `(first_index, dim)` steps such as `((0, 128), (20, 64))`, or a `ChiProfile` |

Dicts are keyed by coordinate or `"*"` (every other coordinate).
Fock profiles repeat their last entry, so `(4,)` means 4 along the whole chain.
Pass `{}` for both OBB fields to disable OBB.

Sites are named `system` (root), `router_<name>`, and `bath_<anchor>_<k>` with k = 0 next to the system.
An OBB-split site `s` becomes a backbone `obb_s` with a leaf `s`; the leaf keeps the Fock space, its observables and Fock growth.

## Adaptive growth

| Field | `ChainGrowth`: activates chain sites | `FockGrowth`: adds Fock levels |
| --- | --- | --- |
| `thresh` | Occupation that triggers growth | Population that triggers growth |
| `offset` | Monitored site: this many before the last active site | Monitored level: this many below the highest |
| `step` | Sites added per growth event | Levels added per growth event |
| `init_len`, `lrc_tail_tol` | Initial active length, extended until each long-range profile leaves at most `lrc_tail_tol` of its coordinate's squared coupling beyond it | — |

Growth is checked before each sweep. `None` disables it: every chain site is active, or Fock dimensions stay fixed.
The thresholds trigger growth; they are not error bounds.

## Pulses

Pass `pulse=GaussianPulse(amplitude=..., omega=..., center=..., fwhm=...)` (atomic units; `fwhm` of the field envelope) to drive absorption from S0 instead of starting from the dipole-weighted doorway state.

## Measurements and plots

Measurements include `dcf` and `dcf_<state>` (undriven runs only), populations (`S0`, `D1`, ...), coherences (`S0D1`, `D1D2`, ...), `fock_occ_<site>`, `fock_occ_sq_<site>`, `fock_edge_<offset>_<site>` and `phys_dim_<site>`.

`plot_aie_run(h5_path, system)` writes `spectrum.png`, `populations.png`, `coherences.png`, `fock_occ.png`, `fock_edge.png`, `fock_dim.png`, `schmidt.png` (chain bonds) and, when present, `schmidt_obb.png` (OBB bonds) and `schmidt_router.png` (router bonds). Runs call it at every write.
