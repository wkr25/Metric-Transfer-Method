#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-$HOME/METRIC_TRANSFER_PARATERA}

echo "DISK:"
df -h "$ROOT" 2>/dev/null || df -h "$HOME"

echo
echo "TOP LEVEL:"
find "$ROOT" -maxdepth 2 -mindepth 1 -type d 2>/dev/null | sort

echo
echo "SIZES:"
du -h --max-depth=2 "$ROOT" 2>/dev/null | sort -h | tail -40

