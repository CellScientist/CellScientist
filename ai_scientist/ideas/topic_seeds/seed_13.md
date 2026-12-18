# Topic Seed 13: Down Syndrome Cortex: Developmental Timing Versus Disease-Associated RNA Changes

### Research Question and Competing Explanations

Do DS-control RNA differences reflect different developmental-stage composition or changes within comparable developmental states? Test whether a stage-aware analysis alters the disease association in a biologically motivated cortical cell class.

### Available Data

- `{DATA_ROOT}/human_fetal_cortex_down_syndrome_multiome.h5ad`
- 24,899 observed cells, 35,477 measured RNA features and 30 donors (15 CON, 15 DS).
- This prepared input contains RNA counts with matching gene annotations. The multiome source metadata do not imply an available paired ATAC matrix or external fragments. Old `X_umap` was removed.

### Comparison and Exploration

Compare a pooled disease contrast with a stage-matched or stage-adjusted contrast, using donor-level pseudobulk/state summaries and a composition baseline as appropriate. Audit donor-level stage coverage and feature semantics before constructing a developmental score. A reference trajectory or score must be described as an RNA association and must not use held-out disease labels to define itself.
