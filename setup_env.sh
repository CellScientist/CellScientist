#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="${AI_SCIENTIST_WORKSPACE_ROOT:-$ROOT_DIR}"
VENV_DIR="${AI_SCIENTIST_VENV:-$ROOT_DIR/.venv}"

ENV_FILE="${AI_SCIENTIST_ENV_FILE:-$ROOT_DIR/.env}"
if [[ -f "$ENV_FILE" ]]; then
    set -a
    source "$ENV_FILE"
    set +a
else
    echo "Warning: no API env file found; set AI_SCIENTIST_ENV_FILE or create $ROOT_DIR/.env" >&2
fi

# openai-python uses OPENAI_BASE_URL; the v1 setup uses OPENAI_API_BASE.
if [[ -n "${OPENAI_API_BASE:-}" && -z "${OPENAI_BASE_URL:-}" ]]; then
    export OPENAI_BASE_URL="$OPENAI_API_BASE"
fi

export AI_SCIENTIST_ROOT="$ROOT_DIR"
export AI_SCIENTIST_WORKSPACE_ROOT="$WORKSPACE_ROOT"
export AI_SCIENTIST_ARCHIVE_ROOT="${AI_SCIENTIST_ARCHIVE_ROOT:-$ROOT_DIR/run_archives}"
export AI_SCIENTIST_DATA_ROOT="${AI_SCIENTIST_DATA_ROOT:-$ROOT_DIR/data}"
export AI_SCIENTIST_KB_PATH="${AI_SCIENTIST_KB_PATH:-$ROOT_DIR/knowledge_base}"
if [[ -n "${AI_SCIENTIST_EMBEDDING_MODEL_PATH:-}" ]]; then
    if [[ "$AI_SCIENTIST_EMBEDDING_MODEL_PATH" != /* ]]; then
        export AI_SCIENTIST_EMBEDDING_MODEL_PATH="$ROOT_DIR/${AI_SCIENTIST_EMBEDDING_MODEL_PATH#./}"
    fi
elif [[ -f "$ROOT_DIR/models/bge-m3/modules.json" ]]; then
    export AI_SCIENTIST_EMBEDDING_MODEL_PATH="$ROOT_DIR/models/bge-m3"
fi
export AI_SCIENTIST_GPU_POLICY="${AI_SCIENTIST_GPU_POLICY:-prefer_when_supported}"
for var in AI_SCIENTIST_DATA_ROOT AI_SCIENTIST_KB_PATH AI_SCIENTIST_ARCHIVE_ROOT; do
    if [[ "${!var}" != /* ]]; then
        export "$var=$ROOT_DIR/${!var}"
    fi
done
# This is a hard project budget, not a caller-tunable default.
export AI_SCIENTIST_MAX_GPUS=2
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$WORKSPACE_ROOT/.local/bin:$PATH"
if [[ -z "${AI_SCIENTIST_TECTONIC:-}" ]]; then
    if command -v tectonic >/dev/null 2>&1; then
        export AI_SCIENTIST_TECTONIC="$(command -v tectonic)"
    else
        export AI_SCIENTIST_TECTONIC="$WORKSPACE_ROOT/.texenv/bin/tectonic"
    fi
fi
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ROOT_DIR/.cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$XDG_CACHE_HOME/matplotlib}"
export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export SENTENCE_TRANSFORMERS_HOME="${SENTENCE_TRANSFORMERS_HOME:-$XDG_CACHE_HOME/sentence_transformers}"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME/fontconfig"
if [[ -x "$AI_SCIENTIST_TECTONIC" ]]; then
    export PATH="$(dirname "$AI_SCIENTIST_TECTONIC"):$PATH"
fi

# Keep AI-Scientist runs within the agreed two-GPU budget. Callers can select a
# different pair explicitly, but an unset environment never exposes every GPU.
# A longer request is deterministically truncated before Python/CUDA initializes.
# Do not assume GPU 0/1 on a new host.  If the caller did not choose a
# visibility list, expose at most the first two GPUs when nvidia-smi is usable;
# on CPU hosts leave CUDA_VISIBLE_DEVICES unset.
if [[ -z "${CUDA_VISIBLE_DEVICES+x}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    detected_cuda_devices="$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits 2>/dev/null | head -n 2 | paste -sd, - || true)"
    if [[ -n "$detected_cuda_devices" ]]; then
        export CUDA_VISIBLE_DEVICES="$detected_cuda_devices"
    fi
fi
requested_cuda_devices="${CUDA_VISIBLE_DEVICES-}"
if [[ "$requested_cuda_devices" != "-1" && -n "$requested_cuda_devices" ]]; then
    IFS=',' read -r -a requested_cuda_array <<< "$requested_cuda_devices"
    compact_cuda_array=()
    for cuda_device in "${requested_cuda_array[@]}"; do
        [[ -n "$cuda_device" ]] && compact_cuda_array+=("$cuda_device")
    done
    if (( ${#compact_cuda_array[@]} > 2 )); then
        echo "GPU policy: limiting CUDA_VISIBLE_DEVICES to two devices (${compact_cuda_array[0]},${compact_cuda_array[1]})"
        compact_cuda_array=("${compact_cuda_array[0]}" "${compact_cuda_array[1]}")
    fi
    export CUDA_VISIBLE_DEVICES="$(IFS=','; printf '%s' "${compact_cuda_array[*]}")"
else
    export CUDA_VISIBLE_DEVICES="$requested_cuda_devices"
fi

# The tree-search runs several scientific Python workers concurrently.  Leaving
# BLAS/OpenMP at the host's CPU count makes each worker create hundreds of
# threads and can crash OpenBLAS before an experiment starts.  Respect an
# explicit user setting, but use one native thread per worker by default.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export BLIS_NUM_THREADS="${BLIS_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo "Missing Python environment: $VENV_DIR. Run ./install.sh first." >&2
    return 1 2>/dev/null || exit 1
fi

# The copied virtualenv's activate script may contain absolute paths from the
# source host.  Use the local launcher directly instead of sourcing that stale
# script; its site-packages are still reused by .venv/bin/python.
export VIRTUAL_ENV="$VENV_DIR"
export PATH="$VENV_DIR/bin:$PATH"
hash -r 2>/dev/null || true

echo "Environment: $VIRTUAL_ENV"
echo "Python: $(python --version 2>&1)"
if command -v nvidia-smi >/dev/null 2>&1; then
    host_gpu_count="$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits 2>/dev/null | wc -l | tr -d ' ' || true)"
else
    host_gpu_count=0
fi
echo "Host CUDA devices: ${host_gpu_count:-0} (PyTorch is checked by install.sh)"
echo "Anthropic API: ${ANTHROPIC_API_KEY:+configured}"
echo "OpenAI API: ${OPENAI_API_KEY:+configured}"
echo "Semantic Scholar API: ${S2_API_KEY:+configured (optional)}"
