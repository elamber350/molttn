# molttn

Tree tensor-network dynamics with single-site TDVP and T-TEDOPA workflows for linear vibronic coupling (LVC) models.

| Package | Purpose |
| --- | --- |
| [`treetn`](src/treetn) | General tree states, operators, measurements and TDVP; NumPy or CuPy |
| [`chain_mapping`](src/chain_mapping) | Spectral densities and thermalized star-to-chain mapping |
| [`molecular_systems`](src/molecular_systems) | LVC models, bath-chain networks and molecular dynamics |
| [`plot_style`](src/plot_style) | Shared plotting and export helpers |

`treetn` is independent of the other packages.
`chain_mapping` is independent of the simulation packages.
`molecular_systems` combines both.

## Installation

Run these commands from the `molttn` repository root.

### CPU

```bash
conda env create -f environment_cpu.yml
conda activate molttn-cpu
```

### GPU

```bash
conda env create -f environment.yml
conda activate molttn-gpu
```

Both environment files install the project in editable mode with domain and development dependencies.
The GPU environment also installs CuPy and cuTENSOR; cuTENSOR is optional for acceleration.

For an existing Python environment (Python 3.10 or newer):

```bash
python -m pip install -e .                   # Core: NumPy and h5py
python -m pip install -e ".[domain,dev]"     # Molecular workflows and development
python -m pip install -e ".[visualize]"      # Optional core topology plots
```

All four packages ship together.
The extras install the dependencies needed for their optional functionality.

## Quick start: toy molecular workflow

The toy model has ground state S0 and three excited states S1/S2/S3.
Its three scripts generate spectral densities, map them to bath chains, then run absorption, imaginary-time relaxation and emission (AIE).

**The bundled AIE scripts select `backend="cupy"`.**
For a CPU run, change this to `backend="numpy"` in [toy_model_aie.py](scripts/toy_model/aie/toy_model_aie.py) before running the commands below.
Alternatively, `backend="auto"` detects if cupy and CUDA device is available, falling back to numpy if not. 
The same applies to the molecular examples.

From the repository root, with the chosen environment active:

```bash
python scripts/toy_model/sds/toy_model_sds.py
python scripts/toy_model/bath/toy_model_bath.py
python scripts/toy_model/aie/toy_model_aie.py
```

Inputs and outputs:

| Path | Contents |
| --- | --- |
| `scripts/toy_model/sds/sd_mat.h5` | Generated spectral-density matrix |
| `scripts/toy_model/bath/output/` | Bath coefficients and mapping plots |
| `output/treelayout.png` | Tree topology |
| `output/absorption/`, `output/imaginary/`, `output/emission/` | Saved runs and plots |

## Outputs and resuming

With `output_dir` set, each AIE mode writes `<output_dir>/<mode>/<mode>.h5`, containing measurement histories, the final state, Hamiltonian and metadata.
The file is rewritten atomically at configured write/checkpoint times and at the final time.
Checkpoints also retain `<mode>_t<time>.h5` snapshots.

To resume, set this field in the model's AIE script to a saved `<mode>.h5` or checkpoint file and the mode to start:

```python
resume_from = ("output/absorption/absorption_t5000.h5", "absorption")  # continue absorption
resume_from = ("output/absorption/absorption_t5000.h5", "emission")    # emission from the saved absorption state
```

When the start mode is the saved mode, its time grid must still start at 0 and contain the saved final time; propagation continues from there.
A later start mode begins from the saved final state at its own t = 0. Requested modes before the start mode are skipped, and later ones follow as usual.
Keep the original bath file available.
See the [molecular workflow reference](docs/molecular-workflows.md) for growth settings, pulse recovery, measurements and plotting.

## Core-only usage

`treetn` works independently of the molecular workflows. 
The [core reference](docs/treetn.md) includes a complete CPU example constructing a two-site state and Hamiltonian, evolving them, and recording energy and norm.
It also covers tensor axes, bond embedding, serialization and backend selection.

Evolution accepts `backend="numpy"`, `"cupy"`, or `"auto"`.
The default `"auto"` selects a usable CUDA device or warns once and uses NumPy.
Explicit `"cupy"` requires a working GPU setup.

## Technical reference

- [Tree tensor networks](docs/treetn.md): core example, tensor conventions, HDF5 runs and time-dependent Hamiltonians.
- [Chain mapping](docs/chain-mapping.md): SD construction, units, thermalization, gauges, coefficient generation and file formats.
- [Molecular workflows](docs/molecular-workflows.md): model configuration, adaptive growth, explicit pulses and observables.

## Development

```bash
python -m pytest
python -m ruff check src tests scripts
```

`tests/core/` covers `treetn`; `tests/domain/` covers the domain packages.
Tests enforce both package isolation and the core's internal layer dependencies.
Before moving code across the core/domain boundary, run:

```bash
./scripts/check_core_isolation.sh
```

This installs the core in a temporary environment, verifies that domain libraries are absent, and runs the core tests.

## License

MIT — see [LICENSE](LICENSE).
