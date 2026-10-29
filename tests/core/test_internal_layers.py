import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "src" / "treetn"


@pytest.mark.parametrize(
    "subpackage, allowed",
    [("backend", {"backend"}), ("networks", {"backend", "networks"}), ("algorithms", {"backend", "networks", "algorithms"}), ("dynamics", {"backend", "networks", "algorithms", "dynamics"})],
)
def test_internal_dependencies_follow_package_layers(subpackage, allowed) -> None:
    for path in (PACKAGE_ROOT / subpackage).rglob("*.py"):
        parts = path.relative_to(PACKAGE_ROOT.parent).with_suffix("").parts
        package = ".".join(parts[:-1])
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                target = "." * node.level + (node.module or "")
                targets = [resolve_name(target, package) if node.level else target]
            else:
                continue
            for target in targets:
                assert target != "treetn", f"{path}: import the owning subpackage directly"
                if target.startswith("treetn."):
                    assert target == "treetn._validation" or target.split(".")[1] in allowed, f"{path}: forbidden dependency on {target}"
