# Topic Seed 18: ALS Assay Robustness: Correction Benefit Versus Signal Removal

### Research Question and Competing Explanations

Does accounting for assay improve agreement of ALS-related RNA signals, or remove disease-associated variation together with technical effects? Evaluate the tradeoff within the donor/assay coverage actually present.

### Available Data

- `{DATA_ROOT}/als_spinal_cord_multiome.h5ad`
- Approximately 63,000 cells, 12 donors, ALS=6/control=6, with RNA/3' and Multiome technology labels represented in the cohort.

Dataset counts above are the existing seed's inventory estimates; verify the observed schema and coverage before contracting an analysis.

### Comparison and Exploration

Compare an unadjusted conventional RNA representation with a parsimonious assay-aware analysis, and use composition-only features as an explanatory baseline when appropriate. A fitted integration model is optional and requires suitable counts, overlap and a justified advantage over simple adjustment. Audit whether both disease groups occur in the relevant assays before attempting transfer or stratified comparisons.
