# Gated FD Diagnostic Package

This package contains scripts for the first diagnostic of cross-representation
agreement gated FD.

The diagnostic does not train UNITE. It loads a folder of generated images,
treats each image batch as `x_hat.requires_grad_(True)`, computes FD losses in
frozen Inception / DINO / CLIP feature spaces, and records gradient agreement:

```text
g_I = d L_inception_fd / d x_hat
g_D = d L_dino_fd      / d x_hat
g_C = d L_clip_fd      / d x_hat

agreement = 0.5 * (cos(g_I, g_D) + cos(g_I, g_C))
rho       = p80(null_agreement)
gate      = sigmoid((agreement - rho) / tau)
```

Only statistics are written. There is no optimizer step and no checkpoint save.

## Files

```text
scripts/metric_encoders.py
scripts/compute_real_feature_stats.py
scripts/gated_fd_diagnostic.py
scripts/verify_npz_stats.py
scripts/run_diagnostic_example.sh
requirements.txt
COPY_FROM_OLD_SERVER.md
```

## Install

On the new server:

```bash
cd /mnt/nvme-fast/wkr/UNITE-tokenization-generation
source /mnt/nvme-fast/wkr/.venv/unite/bin/activate

pip install -r /path/to/gated_fd_diagnostic_package/requirements.txt
```

If the server has no internet, copy the model caches listed in
`COPY_FROM_OLD_SERVER.md`.

## Step 1: prepare generated images

Use a fixed checkpoint, preferably the flow baseline:

```text
outputs/official-unite-l-flow-full-10k-b16/checkpoints/0160000.pt
```

Generate a small image folder, for example 1k-5k images. The diagnostic only
requires PNG/JPEG files. Existing FID-eval images can be reused if they were
saved. If not, regenerate them with the repo's existing sampling/eval script.

Recommended output:

```text
outputs/gated_fd_diag/gen_flow_0160000_cfg24/images/
```

## Step 2: compute real feature stats

Use the same encoders as the diagnostic. If ImageNet exists on the new server:

```bash
python /path/to/gated_fd_diagnostic_package/scripts/compute_real_feature_stats.py \
  --data-root /mnt/eb20f54b-f016-4501-a5b2-5dd6afff9d90/data/IMAGENET_1k/train \
  --out-dir outputs/gated_fd_diag/real_stats \
  --models inception dino clip \
  --max-images 50000 \
  --batch-size 64 \
  --device cuda
```

For a faster first check, use balanced 5k:

```bash
python /path/to/gated_fd_diagnostic_package/scripts/compute_real_feature_stats.py \
  --data-root /mnt/eb20f54b-f016-4501-a5b2-5dd6afff9d90/data/IMAGENET_1k/train \
  --out-dir outputs/gated_fd_diag/real_stats_5k \
  --models inception dino clip \
  --balanced-per-class 5 \
  --batch-size 64 \
  --device cuda
```

## Step 3: run diagnostic

```bash
python /path/to/gated_fd_diagnostic_package/scripts/gated_fd_diagnostic.py \
  --gen-image-dir outputs/gated_fd_diag/gen_flow_0160000_cfg24/images \
  --stats-inception outputs/gated_fd_diag/real_stats_5k/inception_stats.npz \
  --stats-dino outputs/gated_fd_diag/real_stats_5k/dino_stats.npz \
  --stats-clip outputs/gated_fd_diag/real_stats_5k/clip_stats.npz \
  --out-jsonl outputs/gated_fd_diag/diag_flow_0160000.jsonl \
  --out-summary outputs/gated_fd_diag/diag_flow_0160000_summary.json \
  --batch-size 8 \
  --queue-size 1024 \
  --max-batches 100 \
  --rho-percentile 80 \
  --fd-weight 0.2 \
  --device cuda
```

## Important interpretation

Good signs:

```text
same-batch agreement > shuffled null agreement
gate_mean is not near 0 or 1
effective_fd_weight_mean = 0.2 * gate_mean is meaningful
positive fraction for Inception-DINO / Inception-CLIP is above random
```

Bad signs:

```text
agreement distribution overlaps null distribution
gate_mean near 0
gate_mean near 1
one witness is consistently negative
```

If the diagnostic has no signal, do not start a multi-day training run.

