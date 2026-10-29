from __future__ import annotations

import re
from pathlib import Path

import tomllib

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_ROOT = REPO_ROOT / "src" / "treetn"

SIBLING_PATTERN = re.compile(r"\b(chain_mapping|molecular_systems|plot_style)\b")

# Core runtime dependencies; domain dependencies belong in the optional extra.
CORE_RUNTIME_DEPS = {"numpy", "h5py"}


def _requirement_name(spec: str) -> str:
    return re.split(r"[<>=!~\[ ]", spec, maxsplit=1)[0].strip()


def test_core_source_never_references_sibling_packages() -> None:
    offenders: list[str] = []
    for path in sorted(CORE_ROOT.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if SIBLING_PATTERN.search(line):
                offenders.append(f"{path.relative_to(CORE_ROOT)}:{lineno}: {line.strip()}")

    assert not offenders, "core source references sibling packages:\n" + "\n".join(offenders)


def test_core_runtime_dependencies_stay_minimal() -> None:
    """Domain-only dependencies belong in the 'domain' extra, not the base list."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    declared = {_requirement_name(dep) for dep in pyproject["project"]["dependencies"]}

    assert declared == CORE_RUNTIME_DEPS, f"base dependencies drifted: {sorted(declared)}. Domain-only requirements belong in [project.optional-dependencies].domain"


def test_domain_dependencies_are_declared_in_the_domain_extra() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    extra = {_requirement_name(dep) for dep in pyproject["project"]["optional-dependencies"]["domain"]}

    assert {"numba", "matplotlib"} <= extra
