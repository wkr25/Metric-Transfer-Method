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

DATA_PATH=${DATA_PATH:-$RUN/data/imagenet}
CKPT_PATH=${CKPT_PATH:-$RUN/checkpoints/flow_0160000.pt}
CONFIG=${CONFIG:-$UNITE_ROOT/configs/official_unite_l_flow_full.yaml}

echo "CHECK_STEP3_ASSETS_START $(date)"
echo "RUN=$RUN"
echo "PY=$PY"
echo "UNITE_ROOT=$UNITE_ROOT"
echo "DATA_PATH=$DATA_PATH"
echo "CKPT_PATH=$CKPT_PATH"
echo "CONFIG=$CONFIG"

fail=0

if [ ! -d "$UNITE_ROOT" ]; then
  echo "MISSING UNITE_ROOT: $UNITE_ROOT" >&2
  fail=1
fi

if [ ! -d "$DATA_PATH" ]; then
  echo "MISSING DATA_PATH: $DATA_PATH" >&2
  echo "Set DATA_PATH=/path/to/imagenet ImageFolder root when running the train script." >&2
  fail=1
else
  echo "DATA_TOP_LEVEL:"
  find "$DATA_PATH" -maxdepth 1 -mindepth 1 | sort | sed -n '1,20p'
fi

if [ ! -f "$CKPT_PATH" ]; then
  echo "MISSING CKPT_PATH: $CKPT_PATH" >&2
  echo "Upload baseline checkpoint to $RUN/checkpoints/flow_0160000.pt or set CKPT_PATH." >&2
  fail=1
else
  ls -lh "$CKPT_PATH"
fi

if [ ! -f "$CONFIG" ]; then
  echo "MISSING CONFIG: $CONFIG" >&2
  fail=1
else
  grep -n "gen_loss_type\|fd_loss_weight\|total_batch_size\|grad_accum_steps\|precision" "$CONFIG" || true
fi

"$PY" - <<'PY'
import importlib
mods = ["torch", "torchvision", "yaml", "wandb", "models.unite", "engines.train"]
for mod in mods:
    try:
        m = importlib.import_module(mod)
        print("IMPORT_OK", mod, getattr(m, "__version__", ""))
    except Exception as exc:
        print("IMPORT_FAIL", mod, repr(exc))
PY

if [ "$fail" != "0" ]; then
  exit 1
fi

echo "CHECK_STEP3_ASSETS_END $(date)"

