#!/usr/bin/env bash
# 运行AI Scientist v2 ideation流程的wrapper脚本
# 确保所有临时文件都存储在项目目录下

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 加载环境变量（API keys等）
source setup_env.sh

# 设置临时目录到项目下（避免占用系统盘）
export TMPDIR="$SCRIPT_DIR/.tmp"
mkdir -p "$TMPDIR"

# 设置输出目录
OUTPUT_DIR="$SCRIPT_DIR/ideation_outputs"
mkdir -p "$OUTPUT_DIR"

# 默认参数
MODEL="${MODEL:-gpt-5.6-sol}"
WORKSHOP_FILE="${WORKSHOP_FILE:?Provide a topic file}"
MAX_GENERATIONS="${MAX_GENERATIONS:-20}"
TOOL_PROTOCOL="${TOOL_PROTOCOL:-native}"

echo "=== AI Scientist v2 Ideation ==="
echo "Model: $MODEL"
echo "Workshop: $WORKSHOP_FILE"
echo "Max generations: $MAX_GENERATIONS"
echo "Candidate reflections: disabled (reflection starts after the Stage 1 probe)"
echo "Tool protocol: $TOOL_PROTOCOL"
echo "Temp dir: $TMPDIR"
echo "Output dir: $OUTPUT_DIR"
echo ""

# 运行ideation
python ai_scientist/perform_ideation_temp_free.py \
  --model "$MODEL" \
  --workshop-file "$WORKSHOP_FILE" \
  --max-num-generations "$MAX_GENERATIONS" \
  --tool-protocol "$TOOL_PROTOCOL" \
  --fresh \
  2>&1 | tee "$OUTPUT_DIR/ideation_$(date +%Y%m%d_%H%M%S).log"

echo ""
echo "✓ Ideation完成，输出保存到: $OUTPUT_DIR"
