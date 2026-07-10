#!/usr/bin/env bash
#SBATCH --job-name=unite-short-col
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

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
COLUMN=${COLUMN:-flow_continuation_smoke}
EXTRA_STEPS=${EXTRA_STEPS:-20}
NPROC=${NPROC:-1}
MASTER_PORT=${MASTER_PORT:-29531}
RESULTS_DIR=${RESULTS_DIR:-$RUN/outputs/short_columns}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-${COLUMN}_extra${EXTRA_STEPS}_$(date +%Y%m%d_%H%M%S)}
BASE_STEP=${BASE_STEP:-}

export WANDB_MODE=${WANDB_MODE:-offline}
export TOKENIZERS_PARALLELISM=false
export UNITE_ROOT
export PYTHONPATH="$UNITE_ROOT:$METRIC_TRANSFER_REPO${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$RUN/logs" "$RESULTS_DIR"

echo "UNITE_SHORT_COLUMN_START $(date)"
echo "HOST=$(hostname)"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi || true
echo "RUN=$RUN"
echo "PY=$PY"
echo "UNITE_ROOT=$UNITE_ROOT"
echo "DATA_PATH=$DATA_PATH"
echo "CKPT_PATH=$CKPT_PATH"
echo "CONFIG=$CONFIG"
echo "COLUMN=$COLUMN"
echo "EXTRA_STEPS=$EXTRA_STEPS"
echo "NPROC=$NPROC"
echo "RESULTS_DIR=$RESULTS_DIR"
echo "EXPERIMENT_NAME=$EXPERIMENT_NAME"

for path in "$UNITE_ROOT" "$DATA_PATH"; do
  if [ ! -d "$path" ]; then
    echo "ERROR: missing directory $path" >&2
    exit 1
  fi
done

for path in "$CKPT_PATH" "$CONFIG"; do
  if [ ! -f "$path" ]; then
    echo "ERROR: missing file $path" >&2
    exit 1
  fi
done

START_STEP=$("$PY" - "$CKPT_PATH" <<'PY'
import sys
import torch

ckpt = torch.load(sys.argv[1], map_location="cpu")

def find_step(obj):
    if isinstance(obj, dict):
        for key in ("global_step", "step", "steps", "iteration", "iter"):
            val = obj.get(key)
            if isinstance(val, int):
                return val
        for key in ("trainer", "train_state", "state", "meta"):
            if key in obj:
                val = find_step(obj[key])
                if val is not None:
                    return val
    return None

step = find_step(ckpt)
print(-1 if step is None else int(step))
PY
)

if [ "$START_STEP" = "-1" ]; then
  if [ -z "$BASE_STEP" ]; then
    echo "ERROR: could not infer global_step from checkpoint. Set BASE_STEP manually." >&2
    exit 1
  fi
  START_STEP="$BASE_STEP"
fi

MAX_TRAIN_STEPS=$((START_STEP + EXTRA_STEPS))
echo "START_STEP=$START_STEP"
echo "MAX_TRAIN_STEPS=$MAX_TRAIN_STEPS"

cd "$UNITE_ROOT"

"$PY" -m torch.distributed.run \
  --nproc_per_node="$NPROC" \
  --master_port="$MASTER_PORT" \
  main_train.py \
  --config "$CONFIG" \
  --data-path "$DATA_PATH" \
  --results-dir "$RESULTS_DIR" \
  --experiment-name "$EXPERIMENT_NAME" \
  --ckpt "$CKPT_PATH" \
  --max-train-steps "$MAX_TRAIN_STEPS"

echo "UNITE_SHORT_COLUMN_END $(date)"

