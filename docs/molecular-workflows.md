# Molecular workflows

[Back to README](../README.md)

## Systems and tree configuration

The methylene blue (diabatic states D1, D2), porphin (Qx, Qy, Bx, By), and example systems are defined once in `src/molecular_systems/lvc/molecules.py` as `ElectronicSystem`s (states, energies, couplings, dipoles), next to their bath correlation blocks (`PORPHIN_BLOCKS`, ...) and named router layouts (`PORPHIN_LAYOUTS`, ...).
Chain generation and AIE import the same object, for example `from molecular_systems.lvc.molecules import TOY_MODEL as SYSTEM`.
Edit the module to change a system for both workflows, or vary parameters in one script with `dataclasses.replace(SYSTEM, energies=...)`.

State names start with a letter and contain only letters and digits (no underscores); S0, id and ham are reserved.
Coordinates follow from the states: `<state>` tuning coordinates, then `<a>_<b>` couplings.
Every model shares the same code path:

| Step | Function |
| --- | --- |
| Generate coefficients | `chain_mapping.generate_bath(sd_mat, BathConfig(...), correlation_blocks=PORPHIN_BLOCKS)` |
| Store / read coefficients | `save_bath`, `load_bath(path)` |
| Define the system | `molecular_systems.ElectronicSystem(name=..., states=..., energies=..., couplings=..., dipoles=...)` |
| Configure the tree | `molecular_systems.TTNConfig(router_layout=RouterLayout(...), ...)` |
| Build networks | `network = molecular_systems.resolve_network(system, bath, ttn_config=...)`, then `build_tno(network)`, `build_initial_tns(network)`; `network.topology` |
| Configure growth | `molecular_systems.ChainGrowth(...)`, `molecular_systems.FockGrowth(...)` |
| Run AIE | `molecular_systems.run_lvc_aie(system, ttn_config=ttn_config, chain_growth=..., fock_growth=..., bath_path=..., ...)` |
| Plot a saved run | `molecular_systems.plot_aie_run(h5_path, system)` |

A new model needs only a new `ElectronicSystem` and, for a correlated bath, its correlation blocks.

### Building and running a model

```python
from molecular_systems import ChainGrowth, ChiProfile, FockGrowth, RouterLayout, TTNConfig, run_lvc_aie
from molecular_systems.lvc.molecules import METHYLENE_BLUE

system = METHYLENE_BLUE
temp_K = 0.0  # Must match bath.hdf5; see the chain-mapping reference.
ttn_config = TTNConfig(
    router_layout=RouterLayout(), router_chi=None, router_chi_by_router={},
    chain_max_len_by_coord={"D1": 3, "D2": 3, "D1_D2": 3},  # Use {} for every coefficient.
    fock_dim_prof=(4,),
    fock_dim_prof_by_coord={"D1": (3, 2)},
    chi_prof=ChiProfile(chi_max=3, chi_min=2, center=0.0, sharpness=6.0),
    chi_prof_by_coord={},
)
chain_growth = ChainGrowth(
    init_len=2,
    lrc_prof_cap_frac=0.999,  # Capture 99.9% of summed squared coupling; None disables weight-based sizing.
    thresh=1e-4, offset=2,
    step=4,                   # Activate up to four sites per growth event.
)
workflow = run_lvc_aie(system, ttn_config=ttn_config, chain_growth=chain_growth, fock_growth=FockGrowth(thresh=1e-8, offset=0, step=1),
                      bath_path="bath.hdf5", temp_K=temp_K, evolve_times_by_mode={"absorption": range(0, 41, 2)})
```

Every `ElectronicSystem`, `TTNConfig`, `ChainGrowth` and `FockGrowth` field except `ElectronicSystem.energy_ref` is required; `energy_ref` defaults to `None`.
`couplings` and `dipoles` require explicit values; neither accepts `None`.
`ElectronicSystem` holds the states, electronic parameters and reference frame; `TTNConfig` holds the tree layout and dimensions; `ChainGrowth` and `FockGrowth` hold the adaptive growth controls.
Reuse one system with different TTN settings for convergence studies.
Router names and chain anchors are checked against the model when building networks.
Saved run metadata uses flat system and TTN configuration fields, including `couplings`, plus nested `chain_growth` and `fock_growth` groups for enabled growth.
`AIERunResult.config` contains that combined metadata mapping.
Pass `None` or `{}` explicitly when you want their documented automatic or empty-override behavior.
`fock_dim_prof` applies to all chains unless an entry in `fock_dim_prof_by_coord` replaces the entire prof for that coordinate.
Pass `{}` for no overrides; unknown coordinate labels raise an error.
Each prof repeats its last entry, so `(4,)` means dimension 4 along the entire chain.

The electronic root holds `(S0, *system.states)`.
Energies are rotating-frame shifted by `system.frame_energy`: `energy_ref`, or the mean excitation energy when it is None.
All excited-state pairs are included automatically.
Mean couplings follow the derived `system.coupling_pairs` order (01, 02, ..., 12, ...); dipoles must be supplied explicitly.
The initial doorway combines S0 with the normalized dipole-weighted excited manifold; emission replaces S0 by the dipole-weighted excited amplitudes.
Recorded measurements are `dcf` and `dcf_<state>` (using `system.states`, e.g. `dcf_D1` or `dcf_Qx`), populations `S0`, `D1`, `D2` for methylene blue (`S0`, `Qx`, `Qy`, `Bx`, `By` for porphin), coherences formed by joining those keys (e.g. `S0D1`, `D1D2`), and per-site `fock_occ_<site>` and `fock_occ_sq_<site>` occupation moments.

Driven absorption omits the DCF channels.

Bath sites are `bath_<chain>_<k>` and the root is `system`.
Router layouts place chains under scalar routers named `router_<router>`; anchors not listed attach to the root.
Each router maps to a sequence of children: strings name bath-chain anchors, and dictionaries declare nested routers.
A sequence can mix both, so the layout alone specifies every chain attachment.
Routers are built as declared; empty routers are omitted.
Routers inherit the `router_chi_by_router` entry of their nearest declared ancestor, else `router_chi`.
Router dimensions must be specified explicitly: provide a numeric `router_chi`, or explicitly pass `router_chi=None` with `router_chi_by_router` covering every router through explicit entries or inheritance.
For layouts without routers, pass `router_chi=None` and `router_chi_by_router={}`.
`METHYLENE_BLUE_LAYOUTS` holds `flat` (all chains on the root) and `tuning` (D1 and D2 under one router).

Methylene blue D1/D2 labels denote the diabatic basis, not adiabatic S1/S2 states.

## Adaptive chain lengths

Pass `chain_growth=ChainGrowth(init_len=..., lrc_prof_cap_frac=..., thresh=..., offset=..., step=...)` to `run_lvc_aie` (required; every field is required).
Fresh runs start each chain with `init_len` active sites, extended for chains with long-range profiles until they capture at least `lrc_prof_cap_frac` of each profile's summed squared coupling (`None` disables that adjustment).
Before each sweep, each chain checks the occupation `offset` sites before its last active site (clamped to the first site).
If it exceeds `thresh`, the chain activates up to `step` new sites, capped at its maximum length.
The step must be a positive integer.
Larger batches reduce the frequency of environment rebuilds.
State amplitudes are zero-padded, local Hamiltonians and measurement operators are rebuilt, and eligible bond dimensions are expanded.
Environments are refreshed once after all growth for that sweep.
Checkpoints save the settings under `metadata/chain_growth`; resume keeps the saved active sites and uses the `chain_growth` supplied to the resumed run.
`chain_growth=None` activates every site and disables chain growth.

## Adaptive Fock dimensions

Pass `fock_growth=FockGrowth(thresh=..., offset=..., step=...)` to `run_lvc_aie`; it is required.
The configured Fock profs specify **initial** dimensions.
At the initial time and after each complete sweep, every bath site measures the normalized probability of state n = d − 1 − `offset`.
Offset 0 selects the highest retained state; use 1 or 2 to monitor one or two levels below it.
It must be a nonnegative integer smaller than every site's initial Fock dimension, and follows each site's current dimension as it grows.
If that probability exceeds `thresh`, the site gains `step` empty levels before the next sweep.
Dimensions only grow, independently at each site.
`fock_growth=None` keeps fixed dimensions while still recording edge populations at offset 0.

The state is zero-padded and the affected Hamiltonian and measurement matrices are rebuilt with the new oscillator matrix elements.
Evolution environments are refreshed after growth.
The same policy applies to absorption, imaginary time, and emission; each phase inherits the preceding phase's final dimensions.

The HDF5 measurement series `fock_edge_<offset>_<site>` (including offset 0) and `phys_dim_<site>` record the monitored probability and dimension **at that sample**, before any next-step growth.
The occupation plots label the selected offset.
Checkpoints save the expanded TNS/TNO and `metadata/fock_growth`; resume uses the saved dimensions and bond ranks.
Supply the original coefficient file and the desired `fock_growth` when resuming.
Keep the same offset (0 when `fock_growth=None`) to continue the saved measurement histories.

This threshold triggers growth; it is not an error bound.
A completed step is not retried, and growth does not restore previously excluded amplitudes.
Time step and bond-dimension convergence remain separate checks.


## Explicit absorption pulses

This example continues from the model configuration above.

Pass `pulse=` to `run_lvc_aie`:

```python
from molecular_systems import GaussianPulse, run_lvc_aie

pulse = GaussianPulse(amplitude=0.01, omega=3.05 / 27.2114, center=1000.0, fwhm=400.0)
workflow = run_lvc_aie(
    system, ttn_config=ttn_config, chain_growth=None, fock_growth=None,
    bath_path="bath.hdf5", temp_K=temp_K, evolve_times_by_mode={"absorption": range(0, 2001, 2)}, pulse=pulse,
)
```

All pulse parameters use atomic units.
`omega` is the angular frequency (equivalently the carrier energy with hbar = 1).
`fwhm` is the **field-envelope** FWHM, not the intensity FWHM.
Convert eV to Hartree by dividing by 27.2114; convert fs to atomic time by dividing by 0.024188843265857.
The carrier is centered on the Gaussian envelope, with no additional phase offset.

Driven absorption starts in the electronic ground state and uses the configured transition dipoles.
The pulse is applied throughout the supplied absorption time grid, including its Gaussian tails; choose steps fine enough to resolve the carrier.
Imaginary-time and emission stages use the static Hamiltonian and existing state preparation.
Without `pulse`, the original dipole-weighted initialization is retained.

Saved outputs and checkpoints contain the pulse parameters.
When resuming, omit `pulse` to recover them automatically; supplying different parameters raises an error.
Resume preserves the original absorption clock and carrier/frame phases.
HDF5 records `pulse` and `pulse_envelope` alongside measurements; normal exports include `driving_pulse.dat` (time, field, envelope in atomic units), and `molecular_systems.plot_aie_run` produces `driving_pulse.png`.
Driven absorption omits `dcf` and state-resolved `dcf_<state>` measurements and does not produce a spectrum plot.
Undriven absorption and emission retain their DCF measurements and spectra.

## Measurements and plots

Undriven absorption and emission doorway states normalize S0 and the combined excited manifold separately to one, giving total norm √2.
`norm.png` plots this norm directly.
Pulse-driven absorption starts in unit-norm S0; imaginary-time steps normalize the full state to one.
`energy.png` restores `energy_ref` times the total excited-state population before converting to eV, without dividing by the total squared norm.
Saved energies remain rotating-frame values.

`plot_aie_run(h5_path, system)` writes `spectrum.png`, `populations.png`, `coherences.png`, `fock_occ.png`, `fock_edge.png`, `fock_dim.png`, `schmidt.png` and, when routers exist, `router_schmidt.png`.
Runs call it after each write.
It loads the measurements once and coordinates the individual plots.
For standalone plots from arrays, use `molecular_systems.lvc.plotting.plot_spectrum_and_dcf` (energy window `half_range` in atomic units) or `molecular_systems.lvc.plotting.plot_driving_pulse`; HDF5 loading lives in `molecular_systems.lvc.results`.
