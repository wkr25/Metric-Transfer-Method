#!/usr/bin/env bash
set -euo pipefail

RUN=${RUN:-$HOME/METRIC_TRANSFER_PARATERA/20260710_bootstrap}
SCRIPT="$RUN/scripts/run_unite_short_column_20260711.sh"

if [ ! -f "$SCRIPT" ]; then
  echo "ERROR: missing script $SCRIPT" >&2
  exit 1
fi

mkdir -p "$RUN/logs"

job_id=$(sbatch --parsable --gpus=1 \
  --export=ALL,RUN="$RUN",COLUMN=flow_continuation_smoke,EXTRA_STEPS="${EXTRA_STEPS:-20}",NPROC="${NPROC:-1}" \
  "$SCRIPT")

echo "SUBMITTED_FLOW_SHORT_SMOKE job_id=$job_id"
echo "Check with: squeue -j $job_id"
echo "Logs: $RUN/logs/unite-short-col-$job_id.out and .err"

