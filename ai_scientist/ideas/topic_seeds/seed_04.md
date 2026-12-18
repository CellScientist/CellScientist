# Topic Seed 04: LUAD Histological Signatures: Donor Transportability Versus Patient Idiosyncrasy

### Research Question and Competing Explanations

A subtype signature can look convincing in pooled cells while depending on a few patients. Which interpretable representation of the TME retains subtype information when donors are held out, and which apparent signals are driven by individual patients? This topic emphasizes transportability rather than decomposing a single biological contrast.

### Available Data

- `{DATA_ROOT}/lung_adenocarcinoma.h5ad`
- Approximately 117,000 cells from 18 donors and four recorded subtype labels.

Dataset counts above are the existing seed's inventory estimates; verify the observed schema and coverage before contracting an analysis.

### Comparison and Exploration

Compare composition-only donor features with a compact RNA-state representation under the same donor-level evaluation. Use a simple regularized model or nearest-centroid baseline appropriate to the observed group counts. All feature selection and supervised tuning must be inside training folds. Examine whether adding RNA information improves or destabilizes the held-out result and identify influential donors.
