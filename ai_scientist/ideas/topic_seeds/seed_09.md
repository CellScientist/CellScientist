# Topic Seed 09: Ovarian Aging and Cycle: Composition Versus Within-Population State

### Research Question and Competing Explanations

Does an observed age- or estrous-stage-associated ovarian signal come from shifts in population abundance, expression within a population, or their combination? Establish one primary exposure using age-by-stage overlap before interpreting either explanation.

### Available Data

- `{DATA_ROOT}/mouse_ovary_slideseq.h5ad`
- 60,809 observed spots, 29,286 measured features and 22 mice.
- All 22 mice are retained (Young=9, Middle=6, Old=7; Estrus=15, Metestrus=7), with original puck and segment labels. The source has no explicit spatial coordinates; old `X_umap` was removed.

### Comparison and Exploration

Compare mouse-level composition with within-population RNA summaries on the same supported animals. Use existing annotations only after checking their provenance and coverage. Choose a biologically motivated program or a transparent PCA/state representation supported by the measured genes. A composition-state comparison requires estimates and uncertainty for both components; absence of a state result cannot support dissociation.
