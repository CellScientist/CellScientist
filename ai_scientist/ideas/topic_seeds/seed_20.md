# Topic Seed 20: PBMC Structure: Preprocessing Stability Versus Algorithmic Imposition

### Research Question and Competing Explanations

Which major expression structures in a single PBMC sample persist across reasonable preprocessing and representation choices, and which depend on those choices? Frame a methodological robustness study with explicit comparators rather than a search for an impressive UMAP.

### Available Data

- `{DATA_ROOT}/pbmc68k_raw_counts.h5ad`
- 68,579 cells from one 10x Fresh 68k PBMC Donor A sample; donor, disease, batch, and cell-type annotations are unavailable.

Dataset counts above are the existing seed's inventory estimates; verify the observed schema and coverage before contracting an analysis.

### Comparison and Exploration

Use a conventional Scanpy/PCA pipeline as the reference and compare one literature-motivated alternative or controlled preprocessing variation. Keep the observed-cell universe aligned, or explicitly record the overlap when QC changes it. Compare cluster/neighbor structure and measured marker-program consistency under observed-cell subsampling. Match analysis capacity and separate sensitivity to resolution from representation effects.
