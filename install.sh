#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="${AI_SCIENTIST_WORKSPACE_ROOT:-$ROOT_DIR}"
VENV_DIR="${AI_SCIENTIST_VENV:-$ROOT_DIR/.venv}"

if [[ -n "${AI_SCIENTIST_BASE_PYTHON:-}" ]]; then
    BASE_PYTHON="$AI_SCIENTIST_BASE_PYTHON"
else
    BASE_PYTHON=""
    for candidate in python3.11 python3.12 python3.10 python3; do
        if command -v "$candidate" >/dev/null 2>&1; then
            BASE_PYTHON="$(command -v "$candidate")"
            break
        fi
    done
fi

if [[ -z "$BASE_PYTHON" || ! -x "$BASE_PYTHON" ]]; then
    echo "Missing a supported Python interpreter (3.10-3.12). Set AI_SCIENTIST_BASE_PYTHON." >&2
    exit 1
fi

"$BASE_PYTHON" - <<'PY'
import sys
if sys.version_info[:2] not in {(3, 10), (3, 11), (3, 12)}:
    raise SystemExit(f"Python 3.10-3.12 is required, found {sys.version.split()[0]}")
PY

mkdir -p "$(dirname "$VENV_DIR")"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

if [[ ! -x "$VENV_DIR/bin/python" || ! -f "$VENV_DIR/bin/activate" ]]; then
    "$BASE_PYTHON" -m venv "$VENV_DIR"
fi

if ! "$VENV_DIR/bin/python" -m pip --version >/dev/null 2>&1; then
    "$VENV_DIR/bin/python" -m ensurepip --upgrade
fi

"$VENV_DIR/bin/python" -m pip install --upgrade pip setuptools wheel

if [[ -n "${PYTORCH_INDEX_URL:-}" ]]; then
    "$VENV_DIR/bin/python" -m pip install --index-url "$PYTORCH_INDEX_URL" \
        torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0
fi

REQUIREMENTS_FILE="${AI_SCIENTIST_REQUIREMENTS_FILE:-$ROOT_DIR/requirements.txt}"
if [[ -z "${AI_SCIENTIST_REQUIREMENTS_FILE:-}" && "${AI_SCIENTIST_USE_LOCK:-0}" == "1" \
    && -f "$ROOT_DIR/requirements.lock-linux-py311.txt" ]]; then
    REQUIREMENTS_FILE="$ROOT_DIR/requirements.lock-linux-py311.txt"
fi
if [[ ! -f "$REQUIREMENTS_FILE" ]]; then
    echo "Requirements file not found: $REQUIREMENTS_FILE" >&2
    exit 1
fi
"$VENV_DIR/bin/python" -m pip install -r "$REQUIREMENTS_FILE"
if [[ "${AI_SCIENTIST_SKIP_IMPORT_CHECK:-0}" == "1" ]]; then
    echo "Skipping import validation (AI_SCIENTIST_SKIP_IMPORT_CHECK=1)"
else
    import_check_prefix=()
    if command -v timeout >/dev/null 2>&1; then
        import_check_prefix=(timeout --foreground "${AI_SCIENTIST_IMPORT_CHECK_TIMEOUT:-600}")
    fi
    "${import_check_prefix[@]}" "$VENV_DIR/bin/python" - <<'PY'
import anndata
import anthropic
import boto3
import chromadb
import coolname
import genson
import igraph
import omegaconf
import openai
import pymupdf4llm
import scanpy
import sentence_transformers
import torch
import scvi
import harmonypy
import bbknn
import leidenalg
import numpy as np
from ai_scientist.analysis_runtime import kmedoids_fit_predict

distance_matrix = np.array([[0.0, 1.0, 8.0, 9.0], [1.0, 0.0, 7.0, 8.0],
                            [8.0, 7.0, 0.0, 1.0], [9.0, 8.0, 1.0, 0.0]])
labels = kmedoids_fit_predict(distance_matrix, 2, random_state=0)
assert labels.shape == (4,), labels

print(f"PyTorch {torch.__version__}; CUDA devices: {torch.cuda.device_count()}")
print("Project analysis runtime: OK")
PY
fi

echo "Installed CellScientist environment at $VENV_DIR"
