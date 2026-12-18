# Topic Seed 16: SMC Perturbation: Population Redistribution Versus Chromatin-State Change

### Research Question and Competing Explanations

For an experimentally supported genotype or diet contrast, does the processed SMC signal reflect redistribution among cell states or a change within comparable states? Establish which observed perturbation contrast is identifiable before choosing the analysis.

### Available Data

- `{DATA_ROOT}/mouse_vascular_smooth_muscle_scatac.h5ad`
- Approximately 88,000 cells from 23 animals; control=14 and Tcf21-KO=9, with genotype/HFD/time coverage that is not fully crossed; only processed H5AD data are available.

Dataset counts above are the existing seed's inventory estimates; verify the observed schema and coverage before contracting an analysis.

### Comparison and Exploration

Audit animal-by-genotype-by-HFD-by-time overlap and inspect whether features are peaks, gene scores or another processed representation. Compare state abundance with within-state feature summaries under one common-time or otherwise supported contrast. Use a conventional PCA/LSI or interpretable score only when its input assumptions and installed implementation match the feature type; name the measured representation accurately.
