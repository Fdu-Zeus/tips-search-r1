#!/usr/bin/env bash
# Source from the experiment root only.
set -eu
umask 077
export ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export OLD="$(dirname "$ROOT")/search_agent_rl" V="${V:-$(command -v python)}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HOME="$ROOT/runtime/home" XDG_CACHE_HOME="$ROOT/runtime/cache" HF_HOME="$ROOT/runtime/hf"
export TORCH_HOME="$ROOT/runtime/torch" TRITON_CACHE_DIR="$ROOT/runtime/triton" VLLM_CACHE_ROOT="$ROOT/runtime/vllm"
export TORCHINDUCTOR_CACHE_DIR="$ROOT/runtime/inductor" MPLCONFIGDIR="$ROOT/runtime/mpl" NUMBA_CACHE_DIR="$ROOT/runtime/numba"
export TMPDIR="$ROOT/runtime/tmp" TMP="$ROOT/runtime/tmp" TEMP="$ROOT/runtime/tmp"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export RAY_USAGE_STATS_ENABLED=0 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 MKL_THREADING_LAYER=GNU TOKENIZERS_PARALLELISM=false
export SEARCH_E4_VALIDATE=1 SEARCH_A1_KV_CAP_BYTES=0 VLLM_ATTENTION_BACKEND=XFORMERS
export CC="${CC:-gcc}" CXX="${CXX:-g++}" TORCHINDUCTOR_COMPILE_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True RAY_DEDUP_LOGS=0 NCCL_SHM_DISABLE=1
export NO_PROXY='127.0.0.1,localhost' no_proxy='127.0.0.1,localhost'
mkdir -p "$HOME" "$TMPDIR" "$HF_HOME" "$XDG_CACHE_HOME" runs reports
export PYTHONPATH="$ROOT:$ROOT/vendor:$ROOT/support"
