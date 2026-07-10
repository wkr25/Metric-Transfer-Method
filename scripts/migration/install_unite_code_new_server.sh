#!/usr/bin/env bash
set -euo pipefail

RUN=${RUN:-$HOME/METRIC_TRANSFER_PARATERA/20260710_bootstrap}
ARCHIVE=${1:-}

if [ -z "$ARCHIVE" ]; then
  echo "Usage: bash install_unite_code_new_server.sh /path/to/unite_code_*.tar.gz" >&2
  exit 2
fi

if [ ! -f "$ARCHIVE" ]; then
  echo "ERROR: archive not found: $ARCHIVE" >&2
  exit 1
fi

mkdir -p "$RUN/external" "$RUN/logs"

echo "INSTALL_UNITE_START $(date)"
echo "RUN=$RUN"
echo "ARCHIVE=$ARCHIVE"

tar -xzf "$ARCHIVE" -C "$RUN/external"

UNITE_ROOT="$RUN/external/UNITE-tokenization-generation"
if [ ! -d "$UNITE_ROOT" ]; then
  found=$(find "$RUN/external" -maxdepth 1 -type d -name "*UNITE*tokenization*generation*" | head -1 || true)
  if [ -n "$found" ]; then
    UNITE_ROOT="$found"
  fi
fi

if [ ! -d "$UNITE_ROOT" ]; then
  echo "ERROR: could not locate extracted UNITE root under $RUN/external" >&2
  find "$RUN/external" -maxdepth 2 -type d | sort | head -80
  exit 1
fi

echo "$UNITE_ROOT" > "$RUN/.unite_root"

echo "UNITE_ROOT=$UNITE_ROOT"
echo "UNITE_TOP_LEVEL:"
find "$UNITE_ROOT" -maxdepth 1 -mindepth 1 | sort | sed -n '1,80p'

echo "UNITE_CODE_SIZE:"
du -sh "$UNITE_ROOT" || true
echo "INSTALL_UNITE_END $(date)"

