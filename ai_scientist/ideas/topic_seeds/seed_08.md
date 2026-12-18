# Topic Seed 08: Kidney Regional Signatures: Transfer Across Sections and Donors

### Research Question and Competing Explanations

Does a regional kidney signature reproduce in another section of the same donor yet fail in a different donor? Determine whether section repeatability exaggerates the transportability of regional composition or expression signatures.

### Available Data

- `{DATA_ROOT}/kidney_50k.h5ad`
- 50,000 observed spots, 32,014 measured features, 9 donors, 17 samples and 34 donor-section units.
- Cortex and medulla labels are retained. The source contains no usable physical coordinates; its old `X_umap` was removed and must not be interpreted as spatial position.

### Comparison and Exploration

Compare section-held-out and donor-held-out evaluation of the same compact regional representation, with a transparent composition baseline and an RNA representation when valid features exist. Keep model capacity and preprocessing comparable. Train and select features only on the training partition. Report each donor's region coverage so a seemingly successful region classifier cannot merely recover donor identity.
