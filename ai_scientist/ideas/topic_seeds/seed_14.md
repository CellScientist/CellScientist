# Topic Seed 14: Down Syndrome RNA Programs: Transfer Across Developmental Stages

### Research Question and Competing Explanations

Do disease-associated RNA programs carry information across observed developmental stages, or are they specific to the stages on which they were identified? Focus on transportability of the program rather than re-estimating a single stage-adjusted disease contrast.

### Available Data

- `{DATA_ROOT}/human_fetal_cortex_down_syndrome_multiome.h5ad`
- 24,899 observed cells, 35,477 measured RNA features and 30 donors (15 CON, 15 DS).
- This prepared input contains RNA counts with matching gene annotations. The multiome source metadata do not imply an available paired ATAC matrix or external fragments. Old `X_umap` was removed.

### Comparison and Exploration

Compare a transparent composition or known-program baseline with an RNA representation from a conventional preprocessing pipeline. Evaluate transfer across stages with adequate DS/control donor coverage, alongside a donor-held-out within-stage comparison when feasible. Keep feature discovery, score fitting and supervised tuning within training data; reuse of donors across evaluations must be disclosed.
