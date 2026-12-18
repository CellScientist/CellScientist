#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
if [[ $# -eq 0 || $1 == --help || $1 == -h || $1 == help ]]; then
    echo "Usage: bash run_ai_scientist.sh evolve TOPIC.md [OUTPUT_DIR]"
    echo "Other modes: ideate TOPIC.md [COUNT], paper IDEAS.json [INDEX], smoke"
    exit 0
fi
source "$ROOT_DIR/setup_env.sh"

MODE="$1"
MODEL="${MODEL:-gpt-5.6-sol}"
export MODEL

case "$MODE" in
    smoke)
        python tests/smoke_test.py
        ;;
    ideate)
        TOPIC_FILE="${2:?Provide a topic file, e.g. ai_scientist/ideas/topic_seeds/seed_01.md}"
        NUM_IDEAS="${3:-20}"
        python ai_scientist/perform_ideation_temp_free.py \
            --workshop-file "$TOPIC_FILE" \
            --model "$MODEL" \
            --max-num-generations "$NUM_IDEAS" \
            --fresh
        ;;
    paper)
        IDEA_FILE="${2:?Provide an ideas JSON file}"
        IDEA_INDEX="${3:-0}"
        python launch_scientist_bfts.py \
            --load_ideas "$IDEA_FILE" \
            --idea_idx "$IDEA_INDEX" \
            --writeup-type icbinb \
            --model-agent "$MODEL" \
            --model_writeup "$MODEL" \
            --model_writeup_small "$MODEL" \
            --model_citation "$MODEL" \
            --model_review "$MODEL" \
            --model_agg_plots "$MODEL"
        ;;
    evolve)
        TOPIC_FILE="${2:?Provide a topic file, e.g. ai_scientist/ideas/topic_seeds/seed_01.md}"
        OUTPUT_DIR="${3:-}"
        EVOLVE_ARGS=(
            --topic-file "$TOPIC_FILE"
            --model "$MODEL"
            --candidate-count "${NUM_IDEAS:-20}"
        )
        if [[ -n "$OUTPUT_DIR" ]]; then
            EVOLVE_ARGS+=(--output-dir "$OUTPUT_DIR")
        fi
        if [[ -n "${CANDIDATE_FILE:-}" ]]; then
            EVOLVE_ARGS+=(--candidate-file "$CANDIDATE_FILE")
        fi
        python launch_idea_evolution.py "${EVOLVE_ARGS[@]}"
        ;;
    *)
        echo "Usage: $0 {smoke|ideate [topic.md] [count]|paper [ideas.json] [index]|evolve [topic.md] [output_dir]}" >&2
        exit 2
        ;;
esac
