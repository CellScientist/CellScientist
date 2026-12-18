# Topic Seed 05: TNBC Response Signals Beyond Assay and Cell Composition

### Research Question and Competing Explanations

Do pretreatment immune features associated with pCR versus residual disease reflect biological state, differences in immune composition, or the mixture of 10x assay versions? Investigate which component carries donor-level response information after the observed technical structure is considered.

### Available Data

- `{DATA_ROOT}/tnbc_50k.h5ad`
- 50,000 observed cells, 32,354 measured features and 101 donors.
- Response labels include pCR, RD and Excluded; both 10x v2 and v3 assays are represented. No spatial coordinates are present in the source.

### Method Direction Preference

Prioritize ideas in which GPU-trained deep representations of measured RNA counts help investigate immune state and donor-level treatment response in the presence of assay variation. Consider installed scvi-tools or PyTorch models when their assumptions fit the observed data. The particular model and experimental design remain choices for the downstream idea and experiment stages. GPU use should contribute to the scientific analysis through actual model training; it does not imply that deep learning must improve the results.

### Comparison and Exploration

Compare an assay/composition baseline with one that adds biologically interpretable within-immune-population RNA features. Use the same eligible donors and compatible preprocessing. Begin with response-by-assay and donor coverage audits; let those determine whether the primary analysis is an adjusted association or a donor-held-out prediction comparison. A cross-assay test is appropriate only if both response groups are supported in each relevant assay.
