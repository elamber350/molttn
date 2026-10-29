import ast
import importlib.util
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "src"


def _module_name(path: Path) -> str:
    relative = path.relative_to(PACKAGE_ROOT).with_suffix("")
    parts = relative.parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _imported_modules(path: Path) -> set[str]:
    module_name = _module_name(path)
    package = module_name if path.name == "__init__.py" else module_name.rpartition(".")[0]
    imported: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            relative_name = "." * node.level + (node.module or "")
            base = importlib.util.resolve_name(relative_name, package) if node.level else relative_name
            imported.add(base)
            if node.module is None:
                imported.update(f"{base}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "EXPORTS" for target in node.targets):
            imported.update(importlib.util.resolve_name(name, package) for name in ast.literal_eval(node.value).values())
    return imported


def test_chain_mapping_does_not_import_simulation_packages() -> None:
    forbidden = ("molecular_systems", "treetn")
    assert (PACKAGE_ROOT / "chain_mapping").is_dir()
    assert not (PACKAGE_ROOT / "chain_mapping" / "systems").exists()
    for path in (PACKAGE_ROOT / "chain_mapping").rglob("*.py"):
        imports = _imported_modules(path)
        assert not any(name.startswith(forbidden) for name in imports), f"{path}: {sorted(imports)}"


@pytest.mark.parametrize(
    "subpackage, forbidden",
    [
        ("shared", ("chain_coeffs", "spectral_densities")),
        ("spectral_densities", ("chain_coeffs",)),
        ("chain_coeffs", ()),
    ],
)
def test_chain_mapping_internal_dependencies(subpackage, forbidden) -> None:
    root = PACKAGE_ROOT / "chain_mapping" / subpackage
    assert root.is_dir()
    forbidden = tuple(f"chain_mapping.{name}" for name in forbidden)
    for path in root.rglob("*.py"):
        imports = _imported_modules(path)
        assert "chain_mapping" not in imports, f"{path}: import the owning subpackage directly"
        assert not any(name.startswith(forbidden) for name in imports), f"{path}: {sorted(imports)}"
