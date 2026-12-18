#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

source setup_env.sh

export TMPDIR="$SCRIPT_DIR/.tmp"
mkdir -p "$TMPDIR"

# setup_env.sh detects up to two GPUs when the caller did not select devices.
# Keep an explicit CUDA_VISIBLE_DEVICES choice untouched here.
if [[ -n "${CUDA_VISIBLE_DEVICES+x}" ]]; then
  export CUDA_VISIBLE_DEVICES
fi

IDEAS_FILE="${IDEAS_FILE:?Provide a generated ideas JSON file}"
MODEL="${MODEL:-gpt-5.6-sol}"

echo "=== AI Scientist v2 Full Pipeline (experiments + writeup + review) ==="
echo "Ideas file: $IDEAS_FILE"
echo "Model: $MODEL"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-auto/CPU}"
echo ""

python launch_scientist_bfts.py \
  --load_ideas "$IDEAS_FILE" \
  --writeup-type icbinb \
  --model-agent "$MODEL" \
  --model_writeup "$MODEL" \
  --model_writeup_small "$MODEL" \
  --model_citation "$MODEL" \
  --model_review "$MODEL" \
  --model_agg_plots "$MODEL" \
  --num_cite_rounds 10
