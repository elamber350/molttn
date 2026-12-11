# Chain mapping and spectral densities

[Back to README](../README.md)

Spectral densities (SDs) go in; bath-chain coefficients (`bath.hdf5`) come out.
Frequencies and SD values are in Hartree; frequency windows and lineshape cutoffs are in cm⁻¹.

## Spectral-density files

An `SDMatrix` holds the SDs and cross SDs of K coordinates on one frequency grid:

| Dataset | Shape | Meaning |
| --- | --- | --- |
| `freqs` | `(M,)` | Increasing nonnegative angular frequencies |
| `coords` | `(K,)` | Coordinate labels for both matrix axes |
| `sd_mat` | `(K, K, M)` | Unthermalized SD matrix J = π L Lᵀ: symmetric, positive semidefinite, zero at ω = 0 |

```python
import numpy as np

from chain_mapping import SDMatrix, load_sd_mat, save_sd_mat

sd_mat = SDMatrix(freqs, np.array([[j_aa, j_ab], [j_ab, j_bb]]), ("A", "B"))  # zeros for absent crosses
save_sd_mat(sd_mat, "sd_mat.h5")
sd_mat = load_sd_mat("sd_mat.h5")
```

Plot SDs before mapping:

```python
from chain_mapping.spectral_densities import plot_sds

plot_sds(sd_mat, temp_K=300.0, output_path="sd_plot.png")
```

## Adding lineshapes

```python
from chain_mapping import SD

debye = SD.from_spec(sd_mat.freqs, shape="debye", cutoff_cm1=30, huang_rhys=0.03)
sd_mat = sd_mat.add("A", debye)
```

Shapes are `"debye"`, `"ohmic"` (exponential cutoff) and `"gaussian"` (also needs `sigma_cm1`); `huang_rhys` = reorganization energy / cutoff.
Any sampled `SD(freqs, vals)` on the same grid can be added too.
`add` returns a new matrix and rescales the affected cross SDs to keep ρᵢⱼ = Jᵢⱼ / √(Jᵢᵢ Jⱼⱼ); `renormalize_cross_sds=False` leaves them unchanged.

## Generating coefficients

Methylene blue, from the repository root:

```python
from chain_mapping import BathConfig, generate_bath, load_sd_mat
from molecular_systems import best_cholesky_blocks

COORDS = ("D1", "D2", "D1_D2")
BLOCKS = (("D1", "D2"), ("D1_D2",))  # correlated coordinate groups
CHAIN_SIZING = {"init_len": 5, "lrc_tail_tol": 1e-2, "chain_max_len_by_coord": {"*": 50, "D1_D2": 20}}

sd_mat = load_sd_mat("scripts/methylene_blue/bath/sd_mat.h5").in_order(COORDS)
config = BathConfig(n_coeffs=800, temp_K=300.0, gauge="cholesky", therm_freq_window_cm1_by_coord=dict.fromkeys(COORDS, (-1000.0, 2500.0)))
blocks = best_cholesky_blocks(sd_mat, config, correlation_blocks=BLOCKS, **CHAIN_SIZING)
bath = generate_bath(sd_mat, config, correlation_blocks=blocks, output_dir=".", extra_metadata={"chain_sizing": CHAIN_SIZING})
```

`generate_bath`:

1. projects J onto `correlation_blocks`, dropping crosses between blocks (`None` keeps every cross);
2. thermalizes at `temp_K` (Tamascelli, PRL 123, 090402): node −ω carries J(ω) n(ω) and node ω carries J(ω)(1 + n(ω));
3. keeps each coordinate's nodes inside its `therm_freq_window_cm1_by_coord` window (omitted coordinates keep every node);
4. factors each block as J = π L Lᵀ and maps every nonzero column of L to a chain of `n_coeffs` sites.

`gauge="cholesky"` (default) uses a lower-triangular L, so the coordinate order within a block decides which chains carry long-range couplings.
`best_cholesky_blocks` picks the order that minimizes ∑ L·(4 + m) over chains, where L is a chain's initial active length under `CHAIN_SIZING` and m its long-range channel count.
`gauge="symmetric"` uses L = D^½ R^½, with R the correlation matrix, and does not depend on order.
A block of n coordinates gives n(n−1)/2 long-range channels in the Cholesky gauge and n(n−1) in the symmetric gauge.

The bath scripts in `scripts/<model>/bath/` follow this example; set `OPTIMIZE_ORDER = False` there to factor in the order written in `BLOCKS`.
`chain_sizing` is saved in the bath metadata, and the AIE scripts read it from there.

`output_dir` receives `bath.hdf5`, `sd_plot.png` and `chain_params.png` (`plot=False` skips the plots; `export_sds=True` also writes the input `sd_mat.h5`).
`load_bath(path, temp_K=...)` reads a bath and checks its temperature.

## Chains

Each chain is a `ChainCoeffs` with one `anchor` coordinate; site i is `bath_<anchor>_i`.

| Array | Meaning |
| --- | --- |
| `ose_prof[i]` | Energy of site i |
| `nnc_prof[i]` | Coupling of site i to the site before it; `nnc_prof[0]` couples site 0 to the system |
| `lrc_profs[j][i]` | Long-range coupling of site i to coordinate `lrc_coords[j]` |
