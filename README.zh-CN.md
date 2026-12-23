<p align="center"><img src="docs/cell.svg" width="66" alt=""></p>
<h1 align="center">CellScientist</h1>
<p align="center">
  <strong>Grounding Autonomous Scientific Discovery in Biological Knowledge and Data</strong><br>
  Yuyang Sun · Tianjie Ju · Xiaotian Wang · Hao Fei
</p>
<p align="center">
  <a href="https://cellscientist.github.io/">🌐 学术主页</a> · <a href="https://cellscientist.github.io/research/CellScientist.pdf">论文 PDF</a> · <a href="https://huggingface.co/spaces/CellScientist/CellScientist"><strong>🤗 在 Hugging Face 下载</strong></a> · <a href="https://cellscientist.github.io/project.html">项目网站</a> · <a href="https://cellscientist.github.io/demo.html">演示</a> · <a href="README.md">English</a>
</p>

CellScientist 是一个面向**单细胞与空间组学**的自主科研智能体。给定研究问题和数据集，它会提出假设，检查数据能支持哪些比较，执行分析，并把论文中的结论与实验记录关联起来。

[快速开始](#先离线检查) · [20 个主题与 12 份数据](docs/DATA.md) · [实验设置](docs/EXPERIMENTS.md) · [引用信息](CITATION.cff) · [许可与来源](NOTICE.md)

## CellScientist 如何开展研究

### 1. 数据能回答什么问题？

以[流感后的肺组织恢复](ai_scientist/ideas/topic_seeds/seed_01.md)为例。观察到的恢复信号变强，可能是因为某类细胞的占比上升，也可能是因为这类细胞内部的基因表达发生了变化。怎样区分这两种解释？

[![图 1。生物学先验帮助提出假设，科学语义对齐检查研究问题、数据、推断单位与实验设计是否匹配。](docs/figure1.png)](docs/figure1.png)

**图 1**　[生物学先验注入](knowledge_base)利用已有研究和分析方法提出不同解释，[科学语义对齐](ai_scientist/research_contract.py)检查实验设计能否区分它们。这份数据中的 123,154 个细胞来自 **25 只小鼠**，因此应以小鼠为独立推断单位。

### 2. 一个假设如何变成可报告的结果？

[![图 2。从候选假设筛选、实验方案固定、四阶段分析，到科学评审和论文生成。](docs/figure2.png)](docs/figure2.png)

**图 2**　智能体先用[小规模试验](ai_scientist/idea_evolution.py)检查可行性，筛选候选假设时排除初步效应量和 *p* 值的影响。方案固定后，依次执行主分析、重采样、证伪检验和敏感性分析。未观察到效应或证据不足的结果同样可以报告。

**[肺组织研究](https://cellscientist.github.io/research/examples/T01.pdf)发现了什么？** 单用感染阶段建模，可解释髓系细胞基因表达评分变异的 72.7%。在已纳入细胞组成的模型中再加入感染阶段，解释率仅增加 0.8 个百分点。智能体在每个阶段内对小鼠进行重采样，检验这一结果是否稳定。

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

## 实验范围

本仓库整理自 2026 年 9 月 22 日的主实验快照，覆盖 20 个主题和 12 份数据。独立消融实验、对照系统、历史运行产物、网站和桌面演示程序均未打包。

论文表 1 汇总五种配置的 300 篇可评分稿件。CellScientist 的两种配置合计 120 篇。一次启动只对应一个主题的一次尝试。完整的第三方评测、原始运行日志和其他系统不在本包内。仅凭这份源码无法逐篇复原论文中的全部数值。
