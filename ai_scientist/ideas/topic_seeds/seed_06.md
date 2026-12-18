# Topic Seed 06: TNBC Immune Heterogeneity Beyond Sampling Depth

### Research Question and Competing Explanations

How much apparent between-patient immune heterogeneity survives adjustment for cell sampling and assay, and is that heterogeneity better represented by composition or RNA state? The goal is to distinguish reproducible patient structure from measurement instability, independently of response prediction.

### Available Data

- `{DATA_ROOT}/tnbc_50k.h5ad`
- 50,000 observed cells, 32,354 measured features and 101 donors.
- Response labels include pCR, RD and Excluded; both 10x v2 and v3 assays are represented. No spatial coordinates are present in the source.

### Method Direction Preference

Prioritize ideas in which GPU-trained deep representations of measured RNA counts help investigate reproducible between-patient immune structure despite sampling and assay variation. Consider installed scvi-tools or PyTorch models when their assumptions fit the observed data. The particular model and experimental design remain choices for the downstream idea and experiment stages. GPU use should contribute to the scientific analysis through actual model training; it does not imply that deep learning must improve the results.

### Comparison and Exploration

Compare observed donor-level composition and interpretable state features with the same summaries under observed-cell depth matching or within-donor subsampling. Where counts and tool support permit, compare a conventional PCA representation with an appropriate assay-aware representation as a focused alternative. Keep donor inclusion and feature semantics aligned across comparisons; use actual fitted representations, not invented latent values.
