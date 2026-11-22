#!/usr/bin/env bash
# Source this AFTER setting CLOX_BASE, CLOX_PYTHON, CLOX_CUDA_HOME as appropriate.
set -e
: "${CLOX_BASE:?Set CLOX_BASE to the parent directory containing Foundation_X}"
CLOX_PYTHON="${CLOX_PYTHON:-$CLOX_BASE/foundationx_env/bin/python}"
CLOX_CUDA_HOME="${CLOX_CUDA_HOME:-/packages/envs/alphapose-cuda-11.3}"
export CLOX_BASE CLOX_PYTHON CLOX_CUDA_HOME
export PYTHONPATH="$CLOX_BASE/foundationx_timm:$CLOX_BASE/msda_py37_build:/etc/python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CLOX_CUDA_HOME/lib/python3.7/site-packages/torch/lib:$CLOX_CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$CLOX_CUDA_HOME/bin:$PATH"
