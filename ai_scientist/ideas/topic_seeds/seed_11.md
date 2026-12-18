# Topic Seed 11: Brain Aging: Shared Signal Versus Region-Specific Biology

### Research Question and Competing Explanations

Does the observed brain-aging signal reflect changing regional cell composition, a common within-cell-type expression program, or region-specific departures? Use the targeted MERFISH panel to discriminate a focused subset of these explanations.

### Available Data

- `{DATA_ROOT}/mouse_brain_aging_merfish.h5ad`
- 37,891 observed MERFISH cells, 374 targeted genes and 12 donors.
- All age groups retain their original donors (4wk=4, 24wk=3, 90wk=5). Original coordinate fields in `obs` and both `obsm['X_spatial_coords']` and `obsm['spatial_coords']` are preserved with the same row selection. Their coordinate systems differ; verify slice/coordinate semantics before spatial analysis. Old PCA/UMAP embeddings were removed.

### Comparison and Exploration

Compare pooled donor-level summaries with region-aware summaries for literature-motivated, well-covered populations. Include a composition baseline and a state score derived only from measured panel genes when interpreting expression changes. Begin with donor-by-age-by-region coverage; select a tractable comparison rather than scanning every interaction. Validated spatial coordinates can help assess localization or sampling boundaries where useful.
