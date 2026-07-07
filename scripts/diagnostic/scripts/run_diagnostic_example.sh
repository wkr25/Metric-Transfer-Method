#!/usr/bin/env bash
set -euo pipefail

PKG_DIR="${PKG_DIR:-/mnt/nvme-fast/wkr/gated_fd_diagnostic_package}"
REPO="${REPO:-/mnt/nvme-fast/wkr/UNITE-tokenization-generation}"
DATA_ROOT="${DATA_ROOT:-/mnt/eb20f54b-f016-4501-a5b2-5dd6afff9d90/data/IMAGENET_1k/train}"
GEN_DIR="${GEN_DIR:-$REPO/outputs/gated_fd_diag/gen_flow_0160000_cfg24/images}"

cd "$REPO"
source /mnt/nvme-fast/wkr/.venv/unite/bin/activate

mkdir -p outputs/gated_fd_diag/real_stats_5k

python "$PKG_DIR/scripts/compute_real_feature_stats.py" \
  --data-root "$DATA_ROOT" \
  --out-dir outputs/gated_fd_diag/real_stats_5k \
  --models inception dino clip \
  --balanced-per-class 5 \
  --batch-size 64 \
  --device cuda

python "$PKG_DIR/scripts/gated_fd_diagnostic.py" \
  --gen-image-dir "$GEN_DIR" \
  --stats-inception outputs/gated_fd_diag/real_stats_5k/inception_stats.npz \
  --stats-dino outputs/gated_fd_diag/real_stats_5k/dino_stats.npz \
  --stats-clip outputs/gated_fd_diag/real_stats_5k/clip_stats.npz \
  --out-jsonl outputs/gated_fd_diag/diag_flow_0160000.jsonl \
  --out-summary outputs/gated_fd_diag/diag_flow_0160000_summary.json \
  --batch-size 8 \
  --queue-size 1024 \
  --queue-init-images 1024 \
  --max-batches 100 \
  --rho-percentile 80 \
  --fd-weight 0.2 \
  --device cuda

