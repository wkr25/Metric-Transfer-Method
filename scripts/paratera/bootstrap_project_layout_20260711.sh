#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-$HOME/METRIC_TRANSFER_PARATERA}
RUN=${RUN:-$ROOT/20260710_bootstrap}

mkdir -p \
  "$ROOT/shared_data" \
  "$ROOT/shared_stats" \
  "$ROOT/shared_checkpoints" \
  "$RUN/src" \
  "$RUN/external" \
  "$RUN/checkpoints" \
  "$RUN/feature_stats" \
  "$RUN/outputs/short_columns" \
  "$RUN/outputs/generated_images" \
  "$RUN/outputs/transfer_matrix" \
  "$RUN/logs" \
  "$RUN/scripts" \
  "$RUN/envs"

if [ -f "$ROOT/shared_checkpoints/flow_0160000.pt" ] && [ ! -e "$RUN/checkpoints/flow_0160000.pt" ]; then
  ln -s "$ROOT/shared_checkpoints/flow_0160000.pt" "$RUN/checkpoints/flow_0160000.pt"
fi

echo "BOOTSTRAP_LAYOUT_READY"
echo "ROOT=$ROOT"
echo "RUN=$RUN"
find "$ROOT" -maxdepth 3 -type d | sort

