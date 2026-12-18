# Topic Seed 19: Neural Crest Development: Biological Progression Versus Batch Alignment

### Research Question and Competing Explanations

Which developmental RNA structure remains after accounting for the observed alignment between day and experimental batch? Determine whether a representation captures reproducible developmental progression or mainly reconstructs the collection design.

### Available Data

- `{DATA_ROOT}/Neural_crest_PNS_neurons_cellxgene.h5ad`
- 10,399 observed cells, selected from 103,999 source cells (floor of source n_obs / 10); all 45,525 source count features, 65/65 donors and 326/326 observed joint strata are retained.
- Original experimental-batch and day labels are preserved, including 43 day labels and the original missing somite-count values. Rare donors/strata are retained subject to their available counts. Old `X_umap` was removed.
- Fixed sampling seed 20260914: primary unit `donor_id`; within-unit strata `author_day`, `author_cell_type`. Sampling reserves at least one observation per observed joint stratum, balances primary-unit quotas subject to capacity, and proportionally allocates the remaining within-unit quota with deterministic remainders. Missing values remain missing strata; no cells, labels, expression values or coordinates were generated.
- `X` contains unchanged, unnormalized measured counts selected from source `raw.X`, stored as CSR float32 after exact-value verification; `var` is the complete matching source `raw.var`. All selected-row `obs` fields and original observation IDs are retained. Historical annotations are source metadata, not newly fitted subset results.
- Each observation includes `source_row_index`, `sampling_probability` (selected/original count in its joint stratum) and `sampling_weight` (the inverse probability).

Load this fixed subset directly; do not downsample it again as an input-preparation step. Sampling is unequal-probability: unweighted subset cell fractions are not original-population fractions. Use the recorded probabilities/weights when the chosen analysis targets the original observation population; expression values have not been multiplied by weights. This input preparation does not change the research question, comparison or validation design.

### Comparison and Exploration

Compare a conventional RNA/PCA representation with a simple batch-aware analysis on donor-level summaries. A fitted integration alternative is justified only where day-batch overlap supports separating their contributions. Inspect donor-by-day-by-batch coverage and select interpretable developmental stages or a supported continuous comparison before evaluating associations. Use a composition baseline to distinguish lineage redistribution from within-lineage progression.
