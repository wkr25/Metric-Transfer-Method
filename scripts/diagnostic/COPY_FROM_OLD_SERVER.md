# What To Copy From The Old Server

Run these commands from the new server, adjusting `NEW_REPO` if needed.

```bash
OLD=wkr@166.111.72.98
OLD_REPO=/mnt/nvme-fast/wkr/UNITE-tokenization-generation
NEW_REPO=/mnt/nvme-fast/wkr/UNITE-tokenization-generation
```

## 1. UNITE checkpoints

Minimum for this diagnostic:

```bash
mkdir -p $NEW_REPO/outputs/official-unite-l-flow-full-10k-b16/checkpoints
rsync -avP $OLD:$OLD_REPO/outputs/official-unite-l-flow-full-10k-b16/checkpoints/0160000.pt \
  $NEW_REPO/outputs/official-unite-l-flow-full-10k-b16/checkpoints/
```

Useful baselines:

```bash
mkdir -p $NEW_REPO/outputs/official-unite-l-fd-w02-full-10k-b16-v2/checkpoints
rsync -avP $OLD:$OLD_REPO/outputs/official-unite-l-fd-w02-full-10k-b16-v2/checkpoints/0160000.pt \
  $NEW_REPO/outputs/official-unite-l-fd-w02-full-10k-b16-v2/checkpoints/
```

No-compile base checkpoint, if the new server does not already have it:

```bash
mkdir -p $NEW_REPO/pretrain_checkpoints
rsync -avP $OLD:$OLD_REPO/pretrain_checkpoints/UNITE-L-nocompile.pt \
  $NEW_REPO/pretrain_checkpoints/
```

## 2. Generated images

The diagnostic needs actual generated PNG/JPEG images, not only `.npz` feature
files. If the old server has saved generated images, copy them:

```bash
mkdir -p $NEW_REPO/outputs/gated_fd_diag/gen_flow_0160000_cfg24
rsync -avP $OLD:$OLD_REPO/outputs/YOUR_SAVED_IMAGE_FOLDER/ \
  $NEW_REPO/outputs/gated_fd_diag/gen_flow_0160000_cfg24/images/
```

If no generated images were saved, regenerate a 1k-5k image folder on the new
server using the existing UNITE sampling/eval script. The old `.npz` feature
files are not enough for image-gradient diagnostic because the script needs
`dL/dx_hat`.

## 3. Real stats or ImageNet

Best option: copy ImageNet or ensure ImageNet exists on the new server, then
compute fresh stats with `compute_real_feature_stats.py`.

Existing ImageNet path on old server:

```text
/mnt/eb20f54b-f016-4501-a5b2-5dd6afff9d90/data/IMAGENET_1k
```

If copying ImageNet is not practical, compute the stats on the old server with
this package and copy the resulting directory:

```bash
rsync -avP $OLD:$OLD_REPO/outputs/gated_fd_diag/real_stats_5k/ \
  $NEW_REPO/outputs/gated_fd_diag/real_stats_5k/
```

Existing old DINO feature caches are useful for comparison, but they may not
match the exact encoder/preprocessing used by this package. Prefer fresh stats.

Important existing DINO cache:

```bash
mkdir -p $NEW_REPO/outputs/feature_stats
rsync -avP $OLD:$OLD_REPO/outputs/feature_stats/imagenet_dino_vitb14_5k_balanced_seed1234.npz \
  $NEW_REPO/outputs/feature_stats/
```

Do not use the old biased cache:

```text
outputs/feature_stats/imagenet_dino_vitb14_5k.npz
```

## 4. Frozen encoder weights / caches

This package uses torchvision/timm encoders by default. If the new server has
no internet, copy model caches:

```bash
rsync -avP $OLD:~/.cache/torch/ ~/.cache/torch/
rsync -avP $OLD:~/.cache/huggingface/ ~/.cache/huggingface/
rsync -avP $OLD:~/.cache/timm/ ~/.cache/timm/
```

If you use the local DINOv2 torch-hub repo elsewhere, also copy:

```text
/mnt/eb20f54b-f016-4501-a5b2-5dd6afff9d90/zbs/torch_hub/hub/facebookresearch_dinov2_main
```

## 5. FID assets

For the repo's original FID eval, copy these assets if needed:

```bash
mkdir -p /mnt/nvme-fast/wkr/unite_assets/fid
rsync -avP $OLD:/mnt/nvme-fast/wkr/unite_assets/fid/ \
  /mnt/nvme-fast/wkr/unite_assets/fid/
```

Environment variables:

```bash
export INCEPTION_WEIGHTS=/mnt/nvme-fast/wkr/unite_assets/fid/weights-inception-2015-12-05-6726825d.pth
export IN256_FID_STATS=/mnt/nvme-fast/wkr/unite_assets/fid/jit_in256_stats.npz
```

The diagnostic package computes its own stats by default, but final paper
evaluation should still use the original repo's FID assets for comparability.

