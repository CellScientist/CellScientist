# Main experiment

## One run

A run takes a single topic and its associated prepared data. The wrapper reads `.env` from the checkout, or the settings file named in `AI_SCIENTIST_ENV_FILE`. Use a dedicated working directory without spaces and a separate output path for every attempt. Configure a model that supports the required provider-native tools and the image review calls used during writing. The preprint labels are GPT-5.6 Sol and Gemini 3.8 Flash. Model IDs and access depend on the endpoint.

| Family | Example run label | Credential | Optional endpoint |
|---|---|---|---|
| GPT | `gpt-5.6-sol` | `OPENAI_API_KEY` | `OPENAI_BASE_URL` |
| Gemini | `gemini-3.8-flash` | `GEMINI_API_KEY` | `GOOGLE_GEMINI_BASE_URL` |

For a live run, set the provider in your shell or local settings, then run the wrapper from the root. Leave `MODEL` unset in `.env` when choosing a model on the command line. The wrapper sources this file after the process environment is set.

```bash
MODEL=gpt-5.6-sol bash run_ai_scientist.sh evolve \
  ai_scientist/ideas/topic_seeds/seed_01.md idea_evolution_runs/T01-gpt-run01
```

Set `AI_SCIENTIST_DATA_ROOT` to a directory containing the [prepared input](DATA.md). Direct Python invocations should use `source setup_env.sh` first so that data and model paths are available before reading the topic.

## Settings in the source snapshot

| Parameter | Default | Where to check |
|---|---|---|
| Initial candidate count | 20 via shell, 10 via direct Python CLI | `NUM_IDEAS`, `--candidate-count` |
| Initial roots | 3 | `EvolutionConfig` in `ai_scientist/idea_evolution.py` |
| Probe iterations | 4 | `--probe-stage1-iters` |
| Maximum idea states | 9 | `--max-idea-states` |
| Full search budgets | 20 / 6 / 6 / 8 | `bfts_config.yaml` |
| Internal runtime and write-up retries | 4 each | `--max-runtime-retries`, `--max-writeup-retries` |
| Generated manuscript format | `icbinb` | `--writeup-type` |

Internal retries happen inside a run. They differ from launching another attempt for a benchmark topic. Preserve the input revision, exact model ID, service version, budget, completed status and failed attempts in any comparison. These are source defaults. There is no per-run historical parameter ledger in this distribution.

## Environment checks

The optional `requirements.lock-linux-py311.txt` was resolved for Linux x86-64 and Python 3.11 during packaging. It is separate from the historical experiment environment. The default requirements pin the matched Torch, TorchVision and TorchAudio versions used for offline CPU testing with scVI. The launcher limits GPU visibility to two devices. Set `CUDA_VISIBLE_DEVICES` to select them.

## Knowledge assets

The three JSONL files supply 28 domain priors, 24 methods and 20 tool experience entries. The [knowledge layer](../knowledge_base/README.md) also supports a separately supplied literature collection. Point `AI_SCIENTIST_EMBEDDING_MODEL_PATH` at the directory of a compatible Sentence Transformers model. The default model name is `BAAI/bge-m3`. Without a local model or an offline cache, library code may fetch weights. The original corpus, index and weights are absent. Changing the corpus or embeddings can change generated hypotheses.

The helper scripts `scripts/build_paper_database.py` and `scripts/build_vector_db_simple.py` are for preparing a new local index. The former can query external services. Neither recreates the exact historical corpus. Review the selected paths, provider settings and collection permissions before running these helpers.

## Outputs and interpretation

Check `pipeline_status.json` for the terminal outcome and inspect `audit_archive/` for the run record. `dataset_facts.json`, `dataset_card.json` and `generated_candidates.json` are emitted as the run progresses. A failed run can contain intermediate results without a completed manuscript. Generated papers use inherited conference-style templates. Their headers do not imply submission or peer review.

The preprint reports 20 topics × 5 configurations × 3 scorable manuscripts. The two CellScientist configurations account for 120 of the 300 scored manuscripts. The paper describes retries after execution failure without score-based selection. Run success and conditional manuscript quality have different denominators.

For Table 1 the external automated judge assessed seven dimensions on a 1–10 scale. The composite is the unweighted mean. Appendix B averages manuscripts within each topic and computes paired differences across 20 topics. The internal writing review in this repository serves a different purpose. A complete replay of the comparison would also need the other systems, the original attempts and outputs, the external scoring configuration and the same hosted models.

## Offline tests

```bash
python -m unittest discover -s tests -p 'test_release_inputs.py'
# In the configured research environment:
python -m pip install pytest
python -m pytest -q tests/test_*.py
```

The default wrapper help and topic inventory do not perform inference. The separate `smoke` command calls a provider and can incur charges. Review the test configuration before enabling any external integration.
