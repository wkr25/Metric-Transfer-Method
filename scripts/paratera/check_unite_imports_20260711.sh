#!/usr/bin/env bash
set -euo pipefail

RUN=${RUN:-$HOME/METRIC_TRANSFER_PARATERA/20260710_bootstrap}

# shellcheck source=/dev/null
source "$RUN/scripts/env_common_metric_cu116_20260710.sh"

if [ -f "$RUN/.unite_root" ]; then
  UNITE_ROOT=$(cat "$RUN/.unite_root")
else
  UNITE_ROOT=${UNITE_ROOT:-$RUN/external/UNITE-tokenization-generation}
fi

if [ ! -d "$UNITE_ROOT" ]; then
  echo "ERROR: UNITE_ROOT not found: $UNITE_ROOT" >&2
  exit 1
fi

export UNITE_ROOT
export PYTHONPATH="$UNITE_ROOT:$METRIC_TRANSFER_REPO${PYTHONPATH:+:$PYTHONPATH}"

echo "CHECK_UNITE_IMPORTS_START $(date)"
echo "RUN=$RUN"
echo "PY=$PY"
echo "UNITE_ROOT=$UNITE_ROOT"

"$PY" - <<'PY'
import importlib
import os
import sys

print("python", sys.executable)
print("unite_root", os.environ["UNITE_ROOT"])

mods = [
    "torch",
    "torchvision",
    "numpy",
    "yaml",
    "models.unite",
    "engines.eval",
    "utils.fid",
]

failed = []
for name in mods:
    try:
        module = importlib.import_module(name)
        print("IMPORT_OK", name, getattr(module, "__version__", ""))
    except Exception as exc:
        print("IMPORT_FAIL", name, repr(exc))
        failed.append(name)

if failed:
    raise SystemExit("IMPORT_FAILED " + ",".join(failed))
PY

echo "CHECK_UNITE_IMPORTS_END $(date)"

