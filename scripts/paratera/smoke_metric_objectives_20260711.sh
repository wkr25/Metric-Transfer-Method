#!/usr/bin/env bash
#SBATCH --job-name=metric-obj-smoke
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

RUN=${RUN:-$HOME/METRIC_TRANSFER_PARATERA/20260710_bootstrap}

# shellcheck source=/dev/null
source "$RUN/scripts/env_common_metric_cu116_20260710.sh"

REPO=${REPO:-$RUN/src/Metric-Transfer-Method}
if [ ! -d "$REPO" ]; then
  echo "ERROR: missing repo: $REPO" >&2
  exit 1
fi

export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

echo "METRIC_OBJECTIVE_SMOKE_START $(date)"
hostname
echo "PY=$PY"
"$PY" -V
cd "$REPO"
"$PY" scripts/tests/test_distribution_losses.py
echo "METRIC_OBJECTIVE_SMOKE_END $(date)"

