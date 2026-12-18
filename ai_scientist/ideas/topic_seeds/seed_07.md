# Topic Seed 07: Kidney Regional Biology Versus Section Sampling

### Research Question and Competing Explanations

Are cortex-medulla differences carried mainly by regional cell composition or by expression changes within comparable populations, and how sensitive are those conclusions to section sampling? Use the anatomical contrast as the organizing biological question.

### Available Data

- `{DATA_ROOT}/kidney_50k.h5ad`
- 50,000 observed spots, 32,014 measured features, 9 donors, 17 samples and 34 donor-section units.
- Cortex and medulla labels are retained. The source contains no usable physical coordinates; its old `X_umap` was removed and must not be interpreted as spatial position.

### Method Direction Preference

Prioritize ideas in which GPU-trained deep representations of measured RNA counts help investigate kidney regional expression programs and their variation across donors and sections. Consider installed scvi-tools or PyTorch models when their assumptions fit the observed spot-level data and available metadata. The particular model and experimental design remain choices for the downstream idea and experiment stages. GPU use should contribute to the scientific analysis through actual model training; it does not imply that deep learning must improve the results. Do not assume spatial coordinates or an identifiable technical correction from the dataset name alone.

### Comparison and Exploration

First verify the actual region labels, donor-section relationships and any observed population annotation. Compare a section-level regional composition baseline with within-population RNA summaries, using donor-balanced weighting and paired regional comparisons where the observed design permits. If observed cell labels are unusable, an explicitly exploratory expression representation may be studied, but inferred clusters must not be presented as validated cell types.
