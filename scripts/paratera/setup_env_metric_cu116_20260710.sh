#!/usr/bin/env bash
set -euo pipefail

RUN=${RUN:-$HOME/METRIC_TRANSFER_PARATERA/20260710_bootstrap}
VENV=${VENV:-$RUN/envs/metric-py39-cu116}
BASE_PY=${BASE_PY:-/home/bingxing2/apps/anaconda/2021.11/bin/python}
TORCH_DIR=${TORCH_DIR:-/home/bingxing2/apps/package/pytorch/1.13.1+cu116_cp39}

mkdir -p "$RUN/envs" "$RUN/logs"
echo "SETUP_METRIC_CU116_START $(date)"

if [ "${RESET_ENV:-0}" = "1" ]; then
  rm -rf "$VENV"
fi

if [ ! -x "$VENV/bin/python" ]; then
  "$BASE_PY" -m venv --system-site-packages "$VENV"
fi

# shellcheck source=/dev/null
source "$RUN/scripts/env_common_metric_cu116_20260710.sh"

VPY="$VENV/bin/python"
PIP=("$VPY" -m pip)
PIP_ARGS=(--no-input --disable-pip-version-check --progress-bar off --no-cache-dir)

echo "RUN=$RUN"
echo "VENV=$VENV"
echo "PY=$VPY"
echo "CUDA_HOME=$CUDA_HOME"
echo "CUDNN_HOME=${CUDNN_HOME:-}"
echo "TORCH_DIR=$TORCH_DIR"

"$VPY" - <<'PY'
import platform
import sys

print("PYTHON", sys.executable)
print("VERSION", sys.version.replace("\n", " "))
print("PLATFORM", platform.platform(), platform.machine())
PY

"${PIP[@]}" --version

for whl in \
  "$TORCH_DIR"/torch-1.13.1+cu116-cp39-cp39-linux_aarch64.whl \
  "$TORCH_DIR"/torchvision-0.14.1a0+5e8e2f1-cp39-cp39-linux_aarch64.whl \
  "$TORCH_DIR"/torchaudio-0.13.1+cu116-cp39-cp39-linux_aarch64.whl
do
  if [ ! -f "$whl" ]; then
    echo "ERROR: missing wheel $whl" >&2
    exit 1
  fi
done

SP=$("$VPY" - <<'PY'
import sysconfig

print(sysconfig.get_paths()["purelib"])
PY
)

rm -rf "$SP"/torch "$SP"/torch-*.dist-info "$SP"/torchvision "$SP"/torchvision-*.dist-info
rm -rf "$SP"/torchaudio "$SP"/torchaudio-*.dist-info "$SP"/functorch "$SP"/~orch*

for whl in \
  "$TORCH_DIR"/torch-1.13.1+cu116-cp39-cp39-linux_aarch64.whl \
  "$TORCH_DIR"/torchvision-0.14.1a0+5e8e2f1-cp39-cp39-linux_aarch64.whl \
  "$TORCH_DIR"/torchaudio-0.13.1+cu116-cp39-cp39-linux_aarch64.whl
do
  echo "EXTRACT $(basename "$whl")"
  "$VPY" -m zipfile -e "$whl" "$SP"
done

"$VPY" - <<'PY'
import torch
import torchvision

print("TORCH_IMPORT_OK", torch.__version__, "cuda_runtime", torch.version.cuda)
print("TORCHVISION_IMPORT_OK", torchvision.__version__)
PY

date > "$RUN/.env_metric_cu116_complete"
echo "ENV_METRIC_CU116_READY $VENV"
echo "SETUP_METRIC_CU116_END $(date)"
