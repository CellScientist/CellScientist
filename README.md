<p align="center"><img src="docs/cell.svg" width="66" alt=""></p>
<h1 align="center">CellScientist</h1>
<p align="center">
  <strong>Grounding Autonomous Scientific Discovery in Biological Knowledge and Data</strong><br>
  Yuyang Sun · Tianjie Ju · Xiaotian Wang · Hao Fei
</p>
<p align="center">
  <a href="https://cellscientist.github.io/">🌐 Homepage</a> · <a href="https://cellscientist.github.io/research/CellScientist.pdf">Paper (PDF)</a> · <a href="https://huggingface.co/spaces/CellScientist/CellScientist"><strong>🤗 Download on Hugging Face</strong></a> · <a href="https://cellscientist.github.io/project.html">Project Website</a> · <a href="https://cellscientist.github.io/demo.html">Demo</a> · <a href="README.zh-CN.md">中文</a>
</p>

CellScientist is an autonomous research agent for **single-cell and spatial omics**. Given a research question and a dataset, it proposes hypotheses, checks which comparisons the data support, runs the analyses and links manuscript claims to recorded results.

[Quick start](#start-offline) · [20 topics and 12 datasets](docs/DATA.md) · [Experiment protocol](docs/EXPERIMENTS.md) · [Citation](CITATION.cff) · [License and sources](NOTICE.md)

## How CellScientist works

### 1. What can the data tell us?

Consider [lung recovery after influenza](ai_scientist/ideas/topic_seeds/seed_01.md). A stronger recovery signal could mean that a cell population became more abundant, or that cells in that population changed their gene expression. How can we tell these explanations apart?

[![Figure 1. Biological priors inform hypothesis generation. Scientific semantic alignment checks whether the data, unit of inference and analysis can answer the question.](docs/figure1.png)](docs/figure1.png)

**Figure 1.** [Comprehensive Biological Prior Injection](knowledge_base) draws on prior studies and methods to suggest competing explanations. [Scientific Semantic Alignment](ai_scientist/research_contract.py) checks whether the study design can distinguish them. The lung atlas contains 123,154 cells from **25 mice**, so the mouse is the independent unit of analysis.

### 2. How does a hypothesis become a reported result?

[![Figure 2. Candidate selection leads to a fixed analysis plan, four stages of testing, scientific review and a manuscript linked to the evidence.](docs/figure2.png)](docs/figure2.png)

**Figure 2.** [Feasibility checks](ai_scientist/idea_evolution.py) guide candidate selection without ranking ideas by preliminary effect sizes or *p*-values. Once the plan is fixed, the agent runs the primary analysis, resampling, falsification tests and sensitivity analyses. The report can include null or inconclusive findings.

**What happened in the [lung study](https://cellscientist.github.io/research/examples/T01.pdf)?** Infection stage alone explained 72.7% of the variation in a myeloid gene expression score. Adding stage to a model that already included cell proportions increased the explained variance by only 0.8 percentage points. The agent checked this result by resampling mice within each stage.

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

This release contains the main CellScientist workflow for 20 topics across 12 datasets, based on the September 22, 2026 research snapshot. Separate ablation runs, baseline systems, historical outputs, the website and the desktop demo are excluded.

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
