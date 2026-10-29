# Chain mapping and spectral densities

[Back to README](../README.md)

## Bath objects

`BathConfig` holds mapping settings.
`generate_bath` and `load_bath` return a `Bath` containing coordinate labels, correlation blocks, chains and mapping metadata.
Each chain stores its mapping temperature as `temp_K` and factor gauge as `gauge` (default: `"cholesky_lower"`).
`Bath.temp_K` and `Bath.gauge` derive their common values and are `None` for an empty bath.
Mixed chain temperatures or gauges are rejected.
Spectral arrays and diagnostics stay internal to generation and plotting.
`save_bath` stores the bath and `load_bath` reconstructs it without a molecular model.
Molecular network builders validate its labels and correlation blocks against the model.
Changing router layouts does not require regenerating coefficients.

## Scalar spectral densities

Spectral densities can be plotted before mapping, without a model or chain coefficients:

```python
from chain_mapping.spectral_densities import load_sd_mat, plot_sds

sd_mat = load_sd_mat("spectral_densities.h5")
plot_sds(sd_mat, temp_K=300.0, output_path="sd_plot.png")
```

`plot_sds` accepts optional per-coordinate `windows` in cm⁻¹, matching `SD` and `BathConfig`; `None` endpoints are unbounded.
Mapping plots also supply the processed `freqs` and `therm_sds` matrix so symmetry projection and the mapping's active frequency windows are reflected in the figure.
`SDMatrix` remains an unthermalized, nonnegative-frequency representation; `SD` validates finite, matching arrays on a strictly increasing grid.
Raw SDs require nonnegative frequencies and a zero value at zero frequency; signed cross densities and empty diagnostic windows are supported.
Use `sd.window(lower_cm1=-500, upper_cm1=2000)` to return a new SD cropped to inclusive, optional bounds while preserving its temperature.
`temp_K` defaults to `0.0`, representing the raw, zero-temperature SD; explicit `None` is rejected.
Negative frequencies require `temp_K>0`, even if their SD values are zero.
Zero-temperature SDs require J(0) = 0.
Finite-temperature SDs permit a nonzero zero-frequency value.
`generate_bath` thermalizes the input `SDMatrix` internally using `BathConfig.temp_K` before applying the configured frequency windows.
`add()` requires matching temperatures and frequency grids.
`reorg_energy_cm1()` integrates the object's samples over the requested window.

## Chain coefficients

Each chain stores equally sized `ose_prof` and `nnc_prof` arrays.
`ose_prof[i]` is the energy of bath site i+1; `nnc_prof[i]` couples it to the preceding site, with `nnc_prof[0]` coupling the system to bath site 1.
Internal hopping uses `nnc_prof[1:]`, and truncation to N bath sites uses `ose_prof[:N]` and `nnc_prof[:N]`.

Chain code uses `ChainCoeffs` from `chain_mapping.chain_coeffs`:

```python
ChainCoeffs("D1", ose_prof=ose_prof, nnc_prof=nnc_prof, temp_K=300.0)  # no long-range coupling profs
ChainCoeffs("D1", ose_prof=ose_prof, nnc_prof=nnc_prof, temp_K=300.0, gauge="cholesky_lower", lrc_profs=(gamma,), lrc_coords=("D2",))
```

`lrc_profs` holds long-range coupling arrays, one per coupled coordinate.
Each array supplies one coefficient per bath site; `chain.n_lrc_profs` is derived from the number of supplied arrays, including all-zero arrays.
Use `lrc_prof` for one prof and `lrc` for one coefficient, and `lrcs` for several scalar coefficients at one site.
Likewise, `nnc` is one coefficient of `nnc_prof`.
`build_chain` generates a `ChainCoeffs` from an anchor measure, required `anchor` and `temp_K`, optional `gauge` (default: `"cholesky_lower"`), and optional matching `lrc_coords` and `coupled_weights_channels`.
Chain MPO tensors accept any number of channels in the supplied order.
The system TNO must connect the corresponding parent-bond slots.
Each bath chain (`ChainCoeffs`) is defined by one anchor and lists the other coordinates (sources) its long-range coupling profs multiply.
The factor gauge sets the source lists: in a block of n correlated coordinates, Cholesky lower/upper gives n(n−1)/2 channels and symmetric gives n(n−1).
K channels need TNO bonds of 3+K at the parent and 4+K inside the chain.

## Generating coefficients

Run from the repository root.
This writes `bath.hdf5` for the [model example](molecular-workflows.md#building-and-running-a-model).

```python
from chain_mapping import SD, BathConfig, generate_bath, load_sd_mat
from molecular_systems.lvc.molecules import METHYLENE_BLUE as SYSTEM
from molecular_systems.lvc.molecules import METHYLENE_BLUE_BLOCKS as BLOCKS

sd_mat = load_sd_mat("scripts/methylene_blue/bath/sd_mat.h5").in_order(SYSTEM.coords)
temp_K = 0.0
debye = SD.from_spec(sd_mat.freqs, shape="debye", cutoff_cm1=30, huang_rhys=0.03)
ohmic = SD.from_spec(sd_mat.freqs, shape="ohmic", cutoff_cm1=100, huang_rhys=0.03)
sd_mat = sd_mat.add("D1", debye)
sd_mat = sd_mat.add("D1", ohmic)
config = BathConfig(n_coeffs=500, temp_K=temp_K, gauge="symmetric", therm_freq_window_cm1_by_coord={"D1": (-2500.0, 2500.0), "D2": (-2500.0, 2500.0), "D1_D2": (-2500.0, 2000.0)})
bath = generate_bath(sd_mat, config, correlation_blocks=BLOCKS, overwrite=True, plot=True, output_dir=".", export_sds=True)
```

The pipeline, identical for every model:

Create a lineshape with `SD.from_spec(freqs, shape=..., cutoff_cm1=..., huang_rhys=...)`.
Frequencies are in Hartree, `cutoff_cm1` is in cm⁻¹, and `huang_rhys` is dimensionless: reorganization energy / cutoff in matching units.
Thus the reorganization energy in cm⁻¹ is `huang_rhys * cutoff_cm1`.
Supported shapes are `"debye"`, exponential-cutoff `"ohmic"`, and `"gaussian"`.
Gaussian requires `sigma_cm1`, its positive standard deviation in cm⁻¹:

```python
gaussian = SD.from_spec(sd_mat.freqs, shape="gaussian", cutoff_cm1=100, sigma_cm1=30, huang_rhys=0.03)
```

Its shape is proportional to ω exp[−(ω − cutoff)²/(2σ²)], with the error-function prefactor normalizing the reorganization energy over positive frequencies.
The sampled grid must resolve the width and cover the tail to recover that integral.

Call `sd_mat.add(coord, sd)` before generation to add the SD.
It accepts any nonnegative, zero-temperature `SD` on exactly the matrix's grid, including custom sampled SDs created directly with `SD(freqs, vals)`.
It returns a new `SDMatrix`, leaving the inputs unchanged, and rescales affected cross SDs to preserve ρᵢⱼ = Jᵢⱼ / √(Jᵢᵢ Jⱼⱼ).
Pass `renormalize_cross_sds=False` to leave the cross SDs unchanged instead.
This choice is recorded in the addition's metadata when disabled.

Matrix arrays and their basic slices are read-only to prevent accidental edits that bypass cross rescaling.
Use `sd_mat.add(coord, sd)` to update a matrix.
Inspect `sd_mat.coords` for axis order, `sd_mat.vals.shape` for dimensions, and `sd_mat.vals[i, j]` for an individual cross SD's values.
Use `sd_mat.in_order(coords)` to reorder both axes with the complete coordinate set.

SD metadata records `modded_coords` and an ordered `added_sds` history of coordinate labels (`coord`) and lineshape parameters (`shape`, `cutoff_cm1`, `huang_rhys`, and `sigma_cm1` for Gaussian additions).
Custom sampled SDs are recorded as `shape="sampled"`, without duplicating their arrays.
Edited analytic samples are also marked as sampled.
Both metadata fields survive SD export and are stored under coefficient metadata's `sd_metadata`.
Plots show the total auto SDs and nonzero cross SDs, without separate curves for added components.

1. Use the supplied SD matrix order.
   Molecular callers first use `sd_mat.in_order(system.coords)` to match their electronic operators.
2. Project onto `correlation_blocks`, supplied as the molecule's `*_BLOCKS` by molecular callers.
   Omitting blocks or supplying `()` allows every cross.
   The largest removed entry is recorded as `correlation_projection_max` in metadata.
3. Thermalize (Tamascelli, PRL 123, 090402): node −ω carries J(ω) n(ω) and node ω carries J(ω)(1 + n(ω)).
   Quadrature uses the trapezoidal rule; a zero-frequency sample (which must be zero) is dropped.
4. Window each coordinate on the thermal node axis (cm⁻¹; negative bounds are allowed above 0 K).
   `therm_freq_window_cm1_by_coord` is a required dictionary of coordinates to `(min, max)` pairs.
   `None` endpoints are unbounded, and omitted coordinates are unrestricted.
   Pass `{}` to keep every node, or `dict.fromkeys(sd_mat.coords, (-2500.0, 2500.0))` for the same window on all coordinates.
   A cross SD survives only where both windows overlap.
5. Factor each block as J = π L Lᵀ in the chosen gauge and map every nonzero factor column to a bath chain.

Gauges: `cholesky_lower` (default; the first coordinate's chain couples to every later one), `cholesky_upper` (its mirror) and `symmetric` (L = D^½ R^½ with R the correlation matrix; for two sources this is the J. Chem. Phys. 155, 144112 normalization).
All three reproduce every correlation exactly.

Generation prints reorganization energies (raw and thermalized; windowed, low-frequency and captured fraction) and active frequency ranges for every coordinate.
`output_dir` (default: `output`) receives `bath.hdf5`, `sd_plot.png`, `chain_params.png` and, with `export_sds=True`, `sd_mat.h5`: the full unthermalized input SDs used for coefficient generation, in the SD input format.
`generate_bath` defaults to `overwrite=True` and `plot=True`; pass `False` to protect an existing coefficient file or skip plots.
`save_bath` still requires explicit `overwrite=True` to replace a file.
`generate_bath(..., output_dir=None)` runs the same pipeline without writing files or plots.

Coefficient files store correlation blocks, JSON metadata, an ordered `anchors` list, and one group named by each anchor with `temp_K`, `gauge`, `ose_prof`, `nnc_prof`, `lrc_profs` (additional sources × sites), and `lrc_coords`.
Each anchor identifies exactly one chain.
No molecular model or router layout is stored.
`load_bath(path, temp_K=...)` validates the bath data and optionally checks temperature when chains are present.
Molecular network builders check correlation blocks against their model.
Chains identify coordinates by name.

## Spectral-density file format

Every model uses `SDMatrix` and one HDF5 input format.
Frequency is the last axis; `vals[i, j]` is the spectrum for coordinate pair `(i, j)`:

| Dataset | Shape | Meaning |
| --- | --- | --- |
| `freqs` | `(M,)` | Increasing nonnegative angular frequencies in Hartree |
| `coords` | `(K,)` | Unique labels for both matrix axes |
| `sd_mat` | `(K, K, M)` | Real symmetric positive semidefinite matrix in Hartree |

The Python field is `sd_mat.coords`; the HDF5 dataset is `coords`.

Build a matrix from a shared frequency grid, a dense array of shape `(coord, coord, frequency)`, and coordinate labels:

```python
import numpy as np

from chain_mapping import SDMatrix

vals = np.array([[j_aa, j_ab], [j_ab, j_bb]])
sd_mat = SDMatrix(freqs, vals, ("A", "B"))
```

Coordinate labels specify the order of both matrix axes.
Supply both cross entries explicitly and use zeros for absent correlations.
All spectra share the supplied grid; no interpolation is performed.
Inputs are copied into read-only arrays.
Use `save_sd_mat(sd_mat, path)` to write inputs.

The root attribute `metadata_json` stores JSON metadata.
The `sd_mat` dataset uses `(coordinate, coordinate, frequency)` order.

The spectral-density convention is J = π L Lᵀ.
Files are assumed to contain unthermalized SDs in Hartree; signed crosses are retained and absent correlations are explicit zeros.
The matrix at zero frequency must be zero.
`save_sd_mat` refuses overwrites unless `overwrite=True` is supplied.

Load once with `sd_mat = load_sd_mat(path)`, then pass `sd_mat` to a coefficient builder.
`sd_mat.vals[i, j]` returns a read-only view of one spectrum.
When scalar SD methods are needed, `SD(sd_mat.freqs, sd_mat.vals[i, j])` wraps the existing arrays without copying.
Use `.copy()` for independent writable arrays; list/array indexing also creates copies.
Both `SD` and `SDMatrix` store frequencies and values in Hartree; `SD.vals` has shape `(M,)` and `SDMatrix.vals` has shape `(K, K, M)`.
Call `sd.reorg_energy_cm1(lower_cm1=0, upper_cm1=200)` to integrate one SD.
Bounds and results are in cm⁻¹; integration uses the Hartree data.
For thermalized SDs, the integral automatically includes negative frequencies and divides by absolute frequency.
SD files are temperature independent.
Set `temp_K` in the chain mapping and AIE scripts; the generated coefficient files record the mapping temperature.
Electronic energies, mean couplings and dipoles are defined by the shared `ElectronicSystem` (or a script-local replacement), in model order; energies and couplings use Hartree and dipoles use atomic units.
SD files contain no electronic parameter arrays, electronic parameter labels or energy-shift field.
`coords` identifies the rows and columns of `sd_mat`.

Mapped chains identify coordinates through `anchor` and `lrc_coords`.
Bath HDF5 files store `anchors` and `chains/<anchor>/lrc_profs`.
