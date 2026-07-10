#!/usr/bin/env bash
set -euo pipefail

SRC=${1:-/mnt/nvme-fast/wkr/UNITE-tokenization-generation}
OUT_DIR=${2:-$HOME/unite_migration_packages}

if [ ! -d "$SRC" ]; then
  echo "ERROR: source directory not found: $SRC" >&2
  exit 1
fi

if [ ! -d "$SRC/models" ] || [ ! -d "$SRC/configs" ]; then
  echo "ERROR: $SRC does not look like the UNITE repo root" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

SRC=$(cd "$SRC" && pwd)
PARENT=$(dirname "$SRC")
BASE=$(basename "$SRC")
STAMP=$(date +%Y%m%d_%H%M%S)
OUT="$OUT_DIR/unite_code_${STAMP}.tar.gz"
MANIFEST="$OUT_DIR/unite_code_${STAMP}_manifest.txt"
SKIPPED="$OUT_DIR/unite_code_${STAMP}_excluded_large_or_binary.txt"

echo "PACKAGE_UNITE_START $(date)"
echo "SRC=$SRC"
echo "OUT=$OUT"

find "$SRC" -type f \( \
  -size +20M \
  -o -name "*.pt" \
  -o -name "*.pth" \
  -o -name "*.ckpt" \
  -o -name "*.safetensors" \
  -o -name "*.npz" \
  -o -name "*.npy" \
  -o -name "*.tar" \
  -o -name "*.tar.gz" \
  -o -name "*.zip" \
  -o -name "*.png" \
  -o -name "*.jpg" \
  -o -name "*.jpeg" \
\) | sort > "$SKIPPED"

tar -C "$PARENT" -czf "$OUT" \
  --exclude="$BASE/.git" \
  --exclude="*/__pycache__/*" \
  --exclude="*/.cache/*" \
  --exclude="*/wandb/*" \
  --exclude="*/runs/*" \
  --exclude="*/outputs/*" \
  --exclude="*/results/*" \
  --exclude="*/checkpoints/*" \
  --exclude="*/ckpts/*" \
  --exclude="*/data/*" \
  --exclude="*/datasets/*" \
  --exclude="*/ImageNet/*" \
  --exclude="*/imagenet/*" \
  --exclude="*.pt" \
  --exclude="*.pth" \
  --exclude="*.ckpt" \
  --exclude="*.safetensors" \
  --exclude="*.npz" \
  --exclude="*.npy" \
  --exclude="*.tar" \
  --exclude="*.tar.gz" \
  --exclude="*.zip" \
  --exclude="*.png" \
  --exclude="*.jpg" \
  --exclude="*.jpeg" \
  "$BASE"

tar -tzf "$OUT" | sort > "$MANIFEST"

echo "PACKAGE_SIZE:"
du -h "$OUT"
echo "MANIFEST=$MANIFEST"
echo "EXCLUDED_CANDIDATES=$SKIPPED"
echo "FIRST_MANIFEST_LINES:"
sed -n '1,80p' "$MANIFEST"
echo "PACKAGE_UNITE_END $(date)"
