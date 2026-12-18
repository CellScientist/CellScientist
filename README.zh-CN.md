# CellScientist 主实验源码

**Grounding Autonomous Scientific Discovery in Biological Knowledge and Data**

[English](README.md) · [数据和主题索引](docs/DATA.md) · [实验设置](docs/EXPERIMENTS.md) · [引用信息](CITATION.cff) · [来源说明](NOTICE.md)

这份源码来自 2026 年 9 月 22 日的主实验快照，覆盖 20 个研究主题和 12 份输入数据。系统从研究问题与本地数据出发，生成候选假设，检查推断单位、目标统计量和分析方案，执行实验并撰写带有证据记录的论文。保留科学语义对齐和生物学先验两项机制。独立消融实验、对照系统、网站、演示版软件及历史运行产物均未打包。

## 先离线检查

在项目根目录执行以下命令。此步骤仅需 Python 3.11 或 3.12 和 Bash，无需数据、API 密钥或第三方 Python 包。

```bash
python -m ai_scientist.topic_input
python -m unittest discover -s tests -p 'test_release_inputs.py'
bash run_ai_scientist.sh --help
```

第一条命令会列出每个主题所需的数据文件。第二条仅验证路径解析和本地配置隔离。数据索引给出了论文附录 A 中的来源、文件名和样本规模。

## 启动一个主题

推荐在隔离的 Linux 环境使用 Python 3.11，另行准备 Tectonic 或兼容的 LaTeX 工具链。完整运行会调用模型服务、产生费用并执行生成的代码。使用只读数据、受限凭据和经过授权的输入，确认允许将相应上下文发送给所配置的服务。不要提交密钥、数据或原始运行记录。

```bash
bash install.sh
cp -n .env.example .env
```

如果使用 Linux x86-64 和 Python 3.11，可将安装命令换为 `AI_SCIENTIST_USE_LOCK=1 bash install.sh`，使用本次整理时生成的固定版本依赖清单。

编辑本机 `.env`，设置 `MODEL` 和对应的服务凭据。将需要的 H5AD 文件放到 `data/` 下，或用 `AI_SCIENTIST_DATA_ROOT` 指向输入目录。请使用不包含空格的路径。检索模型、原始论文库及向量索引需另行准备。

```bash
source setup_env.sh
python -m ai_scientist.topic_input --check 1
python launch_idea_evolution.py --help
```

以下命令会正式发起运行，每次使用独立的输出目录。

```bash
bash run_ai_scientist.sh evolve ai_scientist/ideas/topic_seeds/seed_01.md idea_evolution_runs/T01-run01
```

先查看输出目录下的 `pipeline_status.json`，再结合数据卡、候选方案、日志和图表核查结果。使用生成稿件时应明确披露机器生成情况，详见[上游许可](LICENSE)。

论文表 1 汇总五种配置的 300 篇可评分稿件。CellScientist 的两种配置合计 120 篇。一次启动只对应一个主题的一次尝试。完整的第三方评测、原始运行日志和其他系统不在本包内。仅凭这份源码无法逐篇复原论文中的全部数值。
