# Topic Seed 01: Lung Recovery: Cell Recruitment Versus Within-Compartment Repair

### Research Question and Competing Explanations

Apparent lung recovery can reflect changing cell abundance, changing expression within a compartment, or both. Determine which explanation is supported for a biologically motivated recovery program across the observed post-influenza stages. Use literature and sample coverage to choose the program and a coherent set of comparisons; do not assume monotonic recovery.

### Available Data

- `{DATA_ROOT}/mouse_post_flu.h5ad`
- Approximately 123,000 cells, 25 biological samples/donors, eight sacrifice-day labels, and only two homeostasis donors.

Dataset counts above are the existing seed's inventory estimates; verify the observed schema and coverage before contracting an analysis.

### Comparison and Exploration

Compare a sample-level composition baseline with a within-compartment expression summary, then assess whether composition adjustment changes the observed stage association. Start from observed broad annotations and pseudobulk or transparent gene scores. Resolve gene identifiers and matrix/count semantics before freezing a program. If the headline distinguishes composition from state, estimate both components and their uncertainty rather than relegating one to an unmeasured secondary endpoint.
