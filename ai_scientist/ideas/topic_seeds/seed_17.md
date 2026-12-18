# Topic Seed 17: ALS RNA Signals Beyond Cell Loss and Assay Differences

### Research Question and Competing Explanations

Does an ALS-associated RNA signature remain after accounting for loss or enrichment of the relevant population and the recorded assay mixture? Distinguish an abundance-driven disease signal from a within-population expression difference.

### Available Data

- `{DATA_ROOT}/als_spinal_cord_multiome.h5ad`
- Approximately 63,000 cells from 12 donors (ALS=6, control=6); assay/technology labels are mixed and the current object is mainly gene-expression based.

Dataset counts above are the existing seed's inventory estimates; verify the observed schema and coverage before contracting an analysis.

### Comparison and Exploration

Compare a donor-level composition baseline with a literature-supported RNA-state or pseudobulk summary in well-covered neuronal/glial populations. Audit disease-by-assay coverage and donor metadata first. Use supported matched/adjusted comparisons on consistent donors; do not let a batch adjustment manufacture a disease contrast absent from the design.
