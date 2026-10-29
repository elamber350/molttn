from __future__ import annotations

import importlib
import subprocess
import sys

import pytest


def test_packages_expose_their_own_api() -> None:
    import chain_mapping
    import molecular_systems
    import molecular_systems.lvc.plotting as lvc_plotting
    from molecular_systems import lvc
    from molecular_systems.lvc import molecules
    from molecular_systems.lvc.system import ElectronicSystem

    assert molecular_systems.ElectronicSystem is ElectronicSystem
    for name in lvc.__all__:
        assert getattr(lvc, name) is getattr(molecular_systems, name)
    for name in ("METHYLENE_BLUE", "PORPHIN", "TOY_MODEL"):
        assert not hasattr(molecular_systems, name)
    assert not hasattr(chain_mapping, "CorrelatedModel")
    for name in ("ElectronicSystem", "RouterLayout", "METHYLENE_BLUE", "PORPHIN", "TOY_MODEL"):
        assert not hasattr(chain_mapping, name)
    for package in (chain_mapping, molecular_systems):
        assert not hasattr(package, "MONOMER")
        assert not hasattr(package, "FIVE_STATE")
    assert molecules.TOY_MODEL.name == "toy_model"
    assert molecules.METHYLENE_BLUE.name == "methylene_blue"
    assert molecules.PORPHIN.name == "porphin_D2h"
    assert molecular_systems.ElectronicSystem.__module__ == "molecular_systems.lvc.system"
    assert molecular_systems.RouterLayout.__module__ == "molecular_systems.lvc.layout"
    assert molecular_systems.TTNConfig.__module__ == "molecular_systems.lvc.config"
    assert not hasattr(molecular_systems, "SystemConfig")
    assert not hasattr(molecular_systems, "load_parameters")
    assert not hasattr(chain_mapping, "load_parameters")
    assert callable(molecular_systems.run_lvc_aie)
    assert callable(molecular_systems.plot_aie_run)
    assert chain_mapping.ChainCoeffs.__module__ == "chain_mapping.chain_coeffs.coefficients"
    assert chain_mapping.Bath.__module__ == "chain_mapping.chain_coeffs.coefficients"
    assert chain_mapping.SD.__module__ == "chain_mapping.spectral_densities.core"
    assert chain_mapping.SDMatrix.__module__ == "chain_mapping.spectral_densities.core"
    assert lvc.GaussianPulse.__module__ == "molecular_systems.lvc.pulses"
    assert lvc.AIERunResult.__module__ == "molecular_systems.lvc.results"
    assert molecular_systems.run_lvc_aie.__module__ == "molecular_systems.lvc.workflow"
    assert molecular_systems.ChiProfile.__module__ == "molecular_systems.lvc.config"
    assert callable(lvc.save_aie_outputs)
    assert lvc_plotting.plot_aie_run is molecular_systems.plot_aie_run
    assert callable(lvc_plotting.plot_spectrum_and_dcf)
    assert callable(lvc_plotting.plot_driving_pulse)
    assert not hasattr(lvc_plotting, "plot_aie_spectrum")
    assert "run_aie" not in chain_mapping.__all__


@pytest.mark.parametrize(
    "package_name",
    [
        "chain_mapping",
        "chain_mapping.chain_coeffs",
        "chain_mapping.spectral_densities",
        "molecular_systems",
        "molecular_systems.lvc",
        "molecular_systems.lvc.molecules",
        "molecular_systems.lvc.plotting",
    ],
)
def test_lazy_public_exports_resolve_and_cache(package_name: str) -> None:
    package = importlib.import_module(package_name)
    for name in package.__all__:
        value = getattr(package, name)
        assert package.__dict__[name] is value
    with pytest.raises(AttributeError, match="has no attribute"):
        getattr(package, "missing_public_symbol")


@pytest.mark.parametrize("package_name", ["chain_mapping", "molecular_systems", "molecular_systems.lvc", "molecular_systems.lvc.plotting", "plot_style"])
def test_root_imports_are_lazy_and_independent(package_name: str) -> None:
    package_root = package_name.split(".")[0]
    code = (
        "import importlib, sys\n"
        f"importlib.import_module({package_name!r})\n"
        "roots = {'chain_mapping', 'molecular_systems', 'plot_style', 'treetn', 'matplotlib', 'scipy', 'numba'}\n"
        f"assert not (roots - {{{package_root!r}}}) & {{name.split('.')[0] for name in sys.modules}}\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_old_namespace_is_removed() -> None:
    assert importlib.util.find_spec("aie") is None
    assert importlib.util.find_spec("molecular_systems.aie") is None
    assert importlib.util.find_spec("ttedopa_lvc") is None
    assert importlib.util.find_spec("chain_coeffs") is None


@pytest.mark.parametrize("module_name", ["shared", "spectral_densities", "spectral_densities.core", "spectral_densities.io", "spectral_densities.diagnostics", "spectral_densities.plotting"])
def test_spectral_and_model_imports_do_not_load_chain_generation(module_name) -> None:
    code = (
        "import importlib, sys\n"
        f"importlib.import_module('chain_mapping.' + {module_name!r})\n"
        "assert not any(name.startswith('chain_mapping.chain_coeffs') for name in sys.modules)\n"
        "assert not {'numba', 'scipy', 'matplotlib'} & set(sys.modules)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("module_name", ["molecular_systems.lvc.system", "molecular_systems.lvc.layout", "molecular_systems.lvc.molecules"])
def test_molecular_definitions_do_not_load_chain_generation(module_name):
    code = (
        "import importlib, sys\n"
        f"importlib.import_module({module_name!r})\n"
        "assert not any(name.startswith('chain_mapping.chain_coeffs') for name in sys.modules)\n"
        "assert not {'numba', 'scipy', 'matplotlib', 'treetn'} & set(sys.modules)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
