# Topic Seed 03: LUAD Histology: Immune Recruitment Versus Immune State

### Research Question and Competing Explanations

Histological differences in the tumor microenvironment may be driven by immune-cell abundance or by altered expression within comparable immune populations. Develop a donor-level comparison that discriminates these explanations for supported LUAD subtypes.

### Available Data

- `{DATA_ROOT}/lung_adenocarcinoma.h5ad`
- Approximately 117,000 cells from 18 donors; subtype donor counts are approximately 6, 5, 4, and 3.

Dataset counts above are the existing seed's inventory estimates; verify the observed schema and coverage before contracting an analysis.

### Comparison and Exploration

Use donor-level composition as the baseline and add within-cell-type pseudobulk or a biologically motivated RNA program. Compare conclusions on the same supported donors, accounting for recorded technical factors only where identifiable. Choose the subtype contrast using donor coverage and biological motivation, not the largest observed effect. Record cell-type and donor-level subtype consensus before selecting the endpoint.
