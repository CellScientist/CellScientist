# Topic Seed 12: Microglial Aging: Cross-Region Transfer Versus Regional Identity

### Research Question and Competing Explanations

Is a microglial aging representation shared across brain regions, or does a pooled aging score mainly encode regional identity? Test the portability of a targeted-panel program while separating donor reuse from regional transfer.

### Available Data

- `{DATA_ROOT}/mouse_brain_aging_merfish.h5ad`
- 37,891 observed MERFISH cells, 374 targeted genes and 12 donors.
- All age groups retain their original donors (4wk=4, 24wk=3, 90wk=5). Original coordinate fields in `obs` and both `obsm['X_spatial_coords']` and `obsm['spatial_coords']` are preserved with the same row selection. Their coordinate systems differ; verify slice/coordinate semantics before spatial analysis. Old PCA/UMAP embeddings were removed.

### Comparison and Exploration

Compare a pooled microglial program with region-centered or region-adjusted summaries, and assess whether the age-associated direction transfers to supported regions. Define the program from literature and observed panel coverage, or learn it within training partitions. Include microglial abundance as a baseline/explanatory comparator so a state interpretation is not just a prevalence effect.
