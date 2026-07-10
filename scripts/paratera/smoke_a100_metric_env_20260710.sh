#!/usr/bin/env bash
#SBATCH --job-name=metric-smoke-cu116
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

RUN=${RUN:-$HOME/METRIC_TRANSFER_PARATERA/20260710_bootstrap}

# shellcheck source=/dev/null
source "$RUN/scripts/env_common_metric_cu116_20260710.sh"

echo "SMOKE_CU116_START $(date)"
hostname
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi || true
echo "RUN=$RUN"
echo "PY=$PY"
echo "CUDA_HOME=$CUDA_HOME"
echo "CUDNN_HOME=${CUDNN_HOME:-}"
"$PY" -V

"$PY" - <<'PY'
import sys

import torch
import torchvision

print("python", sys.executable)
print("torch", torch.__version__)
print("torch_cuda_runtime", torch.version.cuda)
print("torchvision", torchvision.__version__)
print("cuda_available", torch.cuda.is_available())
print("cuda_device_count", torch.cuda.device_count())

if not torch.cuda.is_available():
    raise SystemExit("CUDA_NOT_AVAILABLE")

x = torch.ones(8, device="cuda")
print("cuda_tensor_sum", float(x.sum().item()))
print("cuda_device_name", torch.cuda.get_device_name(0))
PY

echo "SMOKE_CU116_END $(date)"
