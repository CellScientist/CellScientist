<p align="center"><img src="docs/cell.svg" width="76" alt="CellScientist pixel robot"></p>

# CellScientist

**Grounding Autonomous Scientific Discovery in Biological Knowledge and Data**

Yuyang Sun, Tianjie Ju, Xiaotian Wang, Hao Fei · Preprint, December 2026

[中文指南](README.zh-CN.md) · [Data and topics](docs/DATA.md) · [Experiment protocol](docs/EXPERIMENTS.md) · [Citation](CITATION.cff) · [Source and license](NOTICE.md)

CellScientist is an autonomous research agent for single-cell and spatial omics. Given a topic brief and a prepared dataset, it proposes hypotheses, checks the proposed comparisons, runs analyses and writes a manuscript linked to recorded results.

This repository contains the **main CellScientist experiment** for 20 topics across 12 input datasets. It is based on the September 22, 2026 main research snapshot. It excludes separate component-removal experiments, other systems, the website and the desktop demonstration.

## What the agent checks

- **Scientific Semantic Alignment** connects the question to a unit of inference, an estimand, controls and decision criteria. The compiler checks these choices against observed dataset properties.
- **Comprehensive Biological Prior Injection** supplies biological priors, established methods, literature and tool constraints during research planning and execution.

For example, [T01](ai_scientist/ideas/topic_seeds/seed_01.md) asks whether the lung recovery signal reflects a shift in cell proportions or a change within a population. The analysis uses the mouse as the unit of inference. The 123,154 cells in this atlas came from 25 mice.

## Start offline

With Python 3.11 or 3.12, run these commands from the repository root. They need no data, model credentials or third-party Python packages.

```bash
python -m ai_scientist.topic_input
python -m unittest discover -s tests -p 'test_release_inputs.py'
bash run_ai_scientist.sh --help
```

The first command lists each topic and the filename it expects. The tests exercise portable path resolution and project configuration isolation. They do not run the research pipeline.

## Run one topic

The research workflow targets Linux with Python 3.11, Bash and a working PDF toolchain. Use a separate environment for generated code. The workflow can run model-written programs, send context to configured providers and incur API charges. Use read-only data mounts, restricted credentials and datasets you are permitted to process with those providers. Treat logs and generated manuscripts as private until reviewed.

1. **Install dependencies.** The installer creates `.venv` and installs the scientific Python stack. Set `AI_SCIENTIST_BASE_PYTHON` to an absolute interpreter path if needed. On Linux x86-64 with Python 3.11, use `AI_SCIENTIST_USE_LOCK=1 bash install.sh` for the release dependency set. Install Tectonic or a compatible LaTeX toolchain separately.
2. **Supply the assets.** See [the input registry](docs/DATA.md) for the precise filenames. Prepare a compatible embedding model and any local literature records needed for the run. The original data, weights and paper index are external.
3. **Configure the model.** Copy `.env.example` to `.env` if you have no local configuration. Set `MODEL` and the matching provider credentials. Use the model identifiers exposed by your deployment. Only source a trusted local settings file.

```bash
bash install.sh
cp -n .env.example .env
# Edit .env locally before continuing.
source setup_env.sh
python -m ai_scientist.topic_input --check 1
python launch_idea_evolution.py --help
```

The following command starts a live research run. Use a fresh output directory for each attempt.

```bash
bash run_ai_scientist.sh evolve ai_scientist/ideas/topic_seeds/seed_01.md idea_evolution_runs/T01-run01
```

Inspect `pipeline_status.json` first. Depending on the stage reached, the run directory also contains a dataset card, candidate pool, lineage and `audit_archive/`. Review the results, controls, failures and underlying code before using any generated claims. Clearly disclose machine generation in manuscripts. See [LICENSE](LICENSE).

## Scope of the reported results

In the preprint, one automated judge scored 300 manuscripts from five configurations. With the same GPT backbone, CellScientist scored higher than OpenScientist on 19 of 20 topics, with a mean paired gain of 0.81 on a 10-point scale (95% CI 0.45–1.11). The scores describe manuscript evaluations. See [the experiment protocol](docs/EXPERIMENTS.md) for the limits of this snapshot and the distinction between scored manuscripts and attempts.

## Repository guide

| Location | Role |
|---|---|
| [launch_idea_evolution.py](launch_idea_evolution.py) | End-to-end entry point |
| [ai_scientist/ideas/topic_seeds](ai_scientist/ideas/topic_seeds) | Twenty research briefs |
| [ai_scientist/research_contract.py](ai_scientist/research_contract.py) | Contract and data checks |
| [knowledge_base](knowledge_base) | Structured priors, methods and tool experience |
| [ai_scientist/treesearch](ai_scientist/treesearch) | Experiment search and execution |
| [bfts_config.yaml](bfts_config.yaml) | Search and execution defaults |
| [tests](tests) | Validation and regression tests |

CellScientist builds on [The AI Scientist-v2](https://github.com/SakanaAI/AI-Scientist_v2). The upstream [source code license](LICENSE) is included in full. Please read its use and redistribution conditions before use.
