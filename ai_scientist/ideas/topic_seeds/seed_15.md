# Topic Seed 15: Protocol-Invariant SLE Representations with scVI

### Research Question and Competing Explanations
Study how systemic lupus erythematosus is represented across donors and processing cohorts.

### Available Data
`{DATA_ROOT}/lupus_50k_subsample.h5ad`
The file contains 50,000 observed cells from 261 donors, SLE and healthy donor labels, four `Processing_Cohort` groups, broad `cell_type` annotations, and donor metadata. The primary unit of inference must be the donor, not the cell.

### Comparison and Exploration
Develop an important and testable question about which donor-level disease representations remain informative when the processing cohort changes. The question may focus on cross-cohort generalization, batch robustness, interpretability, biological signal retention, or a principled combination of these themes.
