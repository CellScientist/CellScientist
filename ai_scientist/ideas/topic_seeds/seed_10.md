# Topic Seed 10: Ovarian State Representation: Physiological Signal Versus Sampling Variation

### Research Question and Competing Explanations

Which representation of ovarian tissue distinguishes supported physiological stages while remaining stable to spot and puck sampling? Evaluate whether apparent stage structure is reproducible measurement or is dominated by how each mouse was sampled.

### Available Data

- `{DATA_ROOT}/mouse_ovary_slideseq.h5ad`
- 60,809 observed spots, 29,286 measured features and 22 mice.
- All 22 mice are retained (Young=9, Middle=6, Old=7; Estrus=15, Metestrus=7), with original puck and segment labels. The source has no explicit spatial coordinates; old `X_umap` was removed.

### Comparison and Exploration

Compare a population-composition representation with a compact expression-based representation, and examine the change under observed-spot depth matching or puck-aware subsampling. Select a supported stage variable before supervised analysis and assess age imbalance. Use the same eligible mice in paired representation comparisons. If making a predictive claim, evaluate on held-out mice with training-only feature selection.
