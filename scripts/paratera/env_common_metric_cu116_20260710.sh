#!/usr/bin/env bash

RUN=${RUN:-$HOME/METRIC_TRANSFER_PARATERA/20260710_bootstrap}
VENV=${VENV:-$RUN/envs/metric-py39-cu116}
export RUN VENV

export ANACONDA_ROOT=${ANACONDA_ROOT:-/home/bingxing2/apps/anaconda/2021.11}
export GCC_HOME=${GCC_HOME:-/home/bingxing2/apps/compilers/gcc/9.3.0}

if [ -z "${CUDA_HOME:-}" ]; then
  for candidate in \
    /home/bingxing2/apps/compilers/cuda/cuda-11.6 \
    /home/bingxing2/apps/compilers/cuda/cuda-11.6.0 \
    /home/bingxing2/apps/compilers/cuda/11.6 \
    /home/bingxing2/apps/compilers/cuda/11.6.0
  do
    if [ -d "$candidate" ]; then
      CUDA_HOME="$candidate"
      break
    fi
  done
fi

if [ -z "${CUDA_HOME:-}" ]; then
  echo "ERROR: could not find a CUDA 11.6 installation under /home/bingxing2/apps/compilers/cuda" >&2
  exit 1
fi

export CUDA_HOME
export CUDA_PATH="$CUDA_HOME"

if [ -z "${CUDNN_HOME:-}" ]; then
  for candidate in \
    /home/bingxing2/apps/cudnn/8.8.1.3_cuda11.x \
    /home/bingxing2/apps/cudnn/8.6.0.163_cuda11.x \
    /home/bingxing2/apps/cudnn/8.4.0.27_cuda11.x
  do
    if [ -d "$candidate" ]; then
      CUDNN_HOME="$candidate"
      break
    fi
  done
fi

export CUDNN_HOME=${CUDNN_HOME:-}
export PATH="$GCC_HOME/bin:$CUDA_HOME/bin:$ANACONDA_ROOT/bin:$ANACONDA_ROOT/condabin:$PATH"

LD_ENTRIES="$GCC_HOME/lib64:$CUDA_HOME/lib64:$CUDA_HOME/extras/CUPTI/lib64:$ANACONDA_ROOT/lib"
if [ -n "$CUDNN_HOME" ]; then
  LD_ENTRIES="$GCC_HOME/lib64:$CUDNN_HOME/lib64:$CUDNN_HOME/lib:$CUDA_HOME/lib64:$CUDA_HOME/extras/CUPTI/lib64:$ANACONDA_ROOT/lib"
fi
export LD_LIBRARY_PATH="$LD_ENTRIES${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [ -n "$CUDNN_HOME" ]; then
  export CPATH="$CUDNN_HOME/include:$CUDA_HOME/extras/CUPTI/include${CPATH:+:$CPATH}"
else
  export CPATH="$CUDA_HOME/extras/CUPTI/include${CPATH:+:$CPATH}"
fi

export METRIC_TRANSFER_REPO="$RUN/src/Metric-Transfer-Method"
export UNITE_ROOT=${UNITE_ROOT:-$RUN/external/UNITE-tokenization-generation}
export PYTHONPATH="$METRIC_TRANSFER_REPO:$UNITE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=${WANDB_MODE:-offline}

if [ -x "$VENV/bin/python" ]; then
  export PATH="$VENV/bin:$PATH"
  export PY="$VENV/bin/python"
else
  export PY="$ANACONDA_ROOT/bin/python"
fi

