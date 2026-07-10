#!/usr/bin/env bash
#SBATCH --job-name=metric-smoke-a100
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

export ANACONDA_ROOT=${ANACONDA_ROOT:-/home/bingxing2/apps/anaconda/2021.11}
export CUDA_HOME=${CUDA_HOME:-/home/bingxing2/apps/compilers/cuda/cuda-12.1}
export CUDA_PATH="$CUDA_HOME"
export CUDNN_HOME=${CUDNN_HOME:-/home/bingxing2/apps/cudnn/8.8.1.3_cuda12.x}
export GCC_HOME=${GCC_HOME:-/home/bingxing2/apps/compilers/gcc/9.3.0}

export PATH="$GCC_HOME/bin:$CUDA_HOME/bin:$ANACONDA_ROOT/bin:$ANACONDA_ROOT/condabin:$PATH"
export LD_LIBRARY_PATH="$GCC_HOME/lib64:$CUDNN_HOME/lib64:$CUDNN_HOME/lib:$CUDA_HOME/lib64:$CUDA_HOME/extras/CUPTI/lib64:$ANACONDA_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

RUN=${RUN:-$HOME/METRIC_TRANSFER_PARATERA/20260710_bootstrap}
mkdir -p "$RUN/logs"

CASL_VENV="$HOME/CASL_PARATERA/20260705_a100_spatial_eval/envs/casl-py39b"
if [ -x "$CASL_VENV/bin/python" ]; then
  PY="$CASL_VENV/bin/python"
else
  PY="$ANACONDA_ROOT/bin/python"
fi

echo "SMOKE_START $(date)"
hostname
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi || true
echo "RUN=$RUN"
echo "PY=$PY"
"$PY" -V

"$PY" - <<'PY'
import sys

print("python", sys.executable)

try:
    import torch

    print("torch", torch.__version__)
    print("cuda_available", torch.cuda.is_available())
    print("cuda_device_count", torch.cuda.device_count())
    if torch.cuda.is_available():
        x = torch.ones(8, device="cuda")
        print("cuda_tensor_sum", float(x.sum().item()))
except Exception as exc:
    print("TORCH_FAIL", repr(exc))
    raise
PY

echo "SMOKE_END $(date)"
