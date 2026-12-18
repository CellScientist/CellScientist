# Source and attribution

CellScientist builds on Sakana AI's [The AI Scientist-v2](https://github.com/SakanaAI/AI-Scientist_v2). The upstream Python namespace `ai_scientist` is retained so saved imports and stage launchers continue to work. This distribution includes the original [The AI Scientist Source Code License, version 1.0](LICENSE). Its terms include use restrictions and an explicit disclosure requirement for machine-generated scientific writing. No alternative license has been assigned here.

The research code extends the upstream system with biological priors, scientific semantic alignment, research contracts, data checks, staged execution, evidence tracking and manuscript generation. Project authors and the preprint title are recorded in [CITATION.cff](CITATION.cff).

The source snapshot is dated September 22, 2026, 08:22 UTC+8. The 20 briefs preserve the topic text with machine-specific dataset paths replaced by `{DATA_ROOT}/filename.h5ad`. The packaged paths are bound at runtime. The distribution also narrows environment loading to the project or an explicit file, excludes local environment files from source snapshots, and updates launch defaults, package documentation and offline checks. Packaging also aligns Torch dependencies with scVI, normalizes symlinked artifact paths and refreshes regression tests for the archived writing and review pipeline. The Gemini client is shared by the main pipeline. The archive excludes the independent ablation project.

The inherited LaTeX templates and style files retain their original notices. The review examples under `ai_scientist/fewshot_examples/` are third-party papers and reviews used as context by the review code. The adapted writing guidance records its [sources](ai_scientist/skills/writingskill/references/sources.md). These materials have separate provenance. Check the applicable redistribution permissions before publishing them. The website artwork used in the README is the CellScientist project icon.

The authors of generated studies are responsible for checking scientific claims, data permissions and disclosures. Cite the relevant datasets and original tools separately.
