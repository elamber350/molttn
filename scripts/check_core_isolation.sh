#!/usr/bin/env bash
# Verify that the core package installs and tests without domain dependencies.
# Usage: ./scripts/check_core_isolation.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Dependencies excluded from the core environment.
FORBIDDEN=(scipy numba matplotlib)

pick_python() {
  if [[ -n "${PYTHON:-}" ]]; then
    echo "$PYTHON"
    return
  fi
  if [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
    echo "$CONDA_PREFIX/bin/python"
    return
  fi
  if command -v conda >/dev/null 2>&1; then
    local env_python
    env_python="$(conda run -n molttn-cpu python -c 'import sys; print(sys.executable)' 2>/dev/null || true)"
    if [[ -n "$env_python" && -x "$env_python" ]]; then
      echo "$env_python"
      return
    fi
  fi
  echo "python3"
}

PYTHON_BIN="$(pick_python)"

if ! "$PYTHON_BIN" -c "import ensurepip" >/dev/null 2>&1; then
  echo "ERROR: $PYTHON_BIN cannot create virtualenvs (no ensurepip)." >&2
  echo "       Set PYTHON=/path/to/a/python that can, then re-run." >&2
  exit 1
fi

VENV_DIR="$(mktemp -d -t core-isolation-XXXXXX)"
trap 'rm -rf "$VENV_DIR"' EXIT

echo "==> Creating clean virtualenv ($PYTHON_BIN)"
"$PYTHON_BIN" -m venv "$VENV_DIR"

echo "==> Installing the base distribution WITHOUT the domain extra"
"$VENV_DIR/bin/python" -m pip --disable-pip-version-check install -e "$REPO_ROOT[dev]"

echo "==> Confirming the domain dependencies are absent"
for mod in "${FORBIDDEN[@]}"; do
  if "$VENV_DIR/bin/python" -c "import $mod" 2>/dev/null; then
    echo "FAIL: $mod is importable in what should be a core-only environment." >&2
    exit 1
  fi
  echo "    $mod is not installed, as expected."
done

echo "==> Confirming importing core does not drag in sibling packages"
"$VENV_DIR/bin/python" - <<'PY'
import sys

import treetn  # noqa: F401

leaked = sorted(m for m in sys.modules if m.split(".")[0] in {"chain_mapping", "molecular_systems", "plot_style"})
if leaked:
    sys.exit(f"FAIL: importing treetn loaded sibling modules: {leaked}")
print("    import treetn loaded no sibling modules.")
PY

echo "==> Running the core test suite in isolation"
"$VENV_DIR/bin/python" -m pytest -q "$REPO_ROOT/tests/core"

echo
echo "PASS: the core package is self-contained."
