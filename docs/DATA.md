# Data for the 20 topics

Each topic uses one prepared AnnData object. The table maps the topic files to the dataset IDs and collection identifiers reported in Appendix A. D08 is retired. For each study, check the collection version, modality, sampling scheme, donor identifiers and matrix semantics against the paper. A collection can contain multiple objects. A matching filename or row count alone cannot identify the exact experimental input.

## Local layout

Place the prepared files directly inside `data/` or set `AI_SCIENTIST_DATA_ROOT` to the directory that contains them. Use a path without spaces or quotes. Relative roots resolve against the repository. The launcher replaces `{DATA_ROOT}` in memory, leaving the tracked Markdown unchanged. Custom topic files with explicit absolute paths are passed through unchanged.

```bash
python -m ai_scientist.topic_input
AI_SCIENTIST_DATA_ROOT=/absolute/path/to/inputs python -m ai_scientist.topic_input --check 1
```

The check looks for a nonempty file and prints the resolved topic. It does not inspect the matrix, fetch data or contact a model.

## Input registry

| Appendix ID | Topics | Expected filename | Runtime observations | Source |
|---|---|---|---|---|
| D01 | 01, 02 | `mouse_post_flu.h5ad` | 123,154 cells | [CELLxGENE collection](https://cellxgene.cziscience.com/collections/606dc65c-ebd8-4f93-ac86-d0789c04863f) |
| D02 | 03, 04 | `lung_adenocarcinoma.h5ad` | 117,266 cells | [CELLxGENE collection](https://cellxgene.cziscience.com/collections/0bebef1a-4607-4584-9070-dacf89a0d635) |
| D03 | 05, 06 | `tnbc_50k.h5ad` | 50,000 cells (fixed subset) | [CELLxGENE collection](https://cellxgene.cziscience.com/collections/ceef2841-5333-46ac-92ef-ccbe0c20fe55) |
| D04 | 07, 08 | `kidney_50k.h5ad` | 50,000 spots (fixed subset) | [CELLxGENE collection](https://cellxgene.cziscience.com/collections/8e880741-bf9a-4c8e-9227-934204631d2a) |
| D05 | 09, 10 | `mouse_ovary_slideseq.h5ad` | 60,809 spots (fixed subset) | [CELLxGENE collection](https://cellxgene.cziscience.com/collections/ed04d975-b0f9-4527-ba1d-7c249ba7b8a0) |
| D06 | 11, 12 | `mouse_brain_aging_merfish.h5ad` | 37,891 cells (fixed subset) | [CELLxGENE collection](https://cellxgene.cziscience.com/collections/31937775-0602-4e52-a799-b6acdd2bac2e) |
| D07 | 13, 14 | `human_fetal_cortex_down_syndrome_multiome.h5ad` | 24,899 cells (RNA subset) | [CELLxGENE collection](https://cellxgene.cziscience.com/collections/0e9fd1d3-ef4c-47c6-a2e4-ef4bfadf7c79) |
| D09 | 16 | `mouse_vascular_smooth_muscle_scatac.h5ad` | 87,718 profiles | [CELLxGENE collection](https://cellxgene.cziscience.com/collections/7a3044e4-6b16-4693-9504-212d9a573f80) |
| D10 | 17, 18 | `als_spinal_cord_multiome.h5ad` | 62,711 nuclei | [CELLxGENE collection](https://cellxgene.cziscience.com/collections/0986e4cd-7a58-405d-9b91-4b199bb4124e) |
| D11 | 19 | `Neural_crest_PNS_neurons_cellxgene.h5ad` | 10,399 cells (fixed subset) | [CELLxGENE collection](https://cellxgene.cziscience.com/collections/45d5d2c3-bc28-4814-aed6-0bb6f0e11c82) |
| D12 | 20 | `pbmc68k_raw_counts.h5ad` | 68,579 cells (filtered CSR) | 10x Genomics, Fresh 68k PBMCs Donor A |
| D13 | 15 | `lupus_50k_subsample.h5ad` | 50,000 cells (local subset) | [CELLxGENE collection](https://cellxgene.cziscience.com/collections/436154da-bcf1-4130-9c8b-120ff9a888f2) |

D04 uses a 50,000-spot input. The paper reports 47,056 spots in the eight-donor paired analysis. For D01 the atlas has 123,154 cells, of which 10,885 are myeloid cells in the case analysis.

The release omits the original data, row-level selection manifests and pretrained weights. Where reported, Appendix A gives sampling details. Preserve the original observation IDs and weights when working with subsets. A new subset is a separate run.

## Topic briefs

- [T01](../ai_scientist/ideas/topic_seeds/seed_01.md) · D01 · Lung Recovery: Cell Recruitment Versus Within-Compartment Repair
- [T02](../ai_scientist/ideas/topic_seeds/seed_02.md) · D01 · Lung Recovery Coordination Beyond Shared Time and Shared Markers
- [T03](../ai_scientist/ideas/topic_seeds/seed_03.md) · D02 · LUAD Histology: Immune Recruitment Versus Immune State
- [T04](../ai_scientist/ideas/topic_seeds/seed_04.md) · D02 · LUAD Histological Signatures: Donor Transportability Versus Patient Idiosyncrasy
- [T05](../ai_scientist/ideas/topic_seeds/seed_05.md) · D03 · TNBC Response Signals Beyond Assay and Cell Composition
- [T06](../ai_scientist/ideas/topic_seeds/seed_06.md) · D03 · TNBC Immune Heterogeneity Beyond Sampling Depth
- [T07](../ai_scientist/ideas/topic_seeds/seed_07.md) · D04 · Kidney Regional Biology Versus Section Sampling
- [T08](../ai_scientist/ideas/topic_seeds/seed_08.md) · D04 · Kidney Regional Signatures: Transfer Across Sections and Donors
- [T09](../ai_scientist/ideas/topic_seeds/seed_09.md) · D05 · Ovarian Aging and Cycle: Composition Versus Within-Population State
- [T10](../ai_scientist/ideas/topic_seeds/seed_10.md) · D05 · Ovarian State Representation: Physiological Signal Versus Sampling Variation
- [T11](../ai_scientist/ideas/topic_seeds/seed_11.md) · D06 · Brain Aging: Shared Signal Versus Region-Specific Biology
- [T12](../ai_scientist/ideas/topic_seeds/seed_12.md) · D06 · Microglial Aging: Cross-Region Transfer Versus Regional Identity
- [T13](../ai_scientist/ideas/topic_seeds/seed_13.md) · D07 · Down Syndrome Cortex: Developmental Timing Versus Disease-Associated RNA Changes
- [T14](../ai_scientist/ideas/topic_seeds/seed_14.md) · D07 · Down Syndrome RNA Programs: Transfer Across Developmental Stages
- [T15](../ai_scientist/ideas/topic_seeds/seed_15.md) · D13 · Protocol-Invariant SLE Representations with scVI
- [T16](../ai_scientist/ideas/topic_seeds/seed_16.md) · D09 · SMC Perturbation: Population Redistribution Versus Chromatin-State Change
- [T17](../ai_scientist/ideas/topic_seeds/seed_17.md) · D10 · ALS RNA Signals Beyond Cell Loss and Assay Differences
- [T18](../ai_scientist/ideas/topic_seeds/seed_18.md) · D10 · ALS Assay Robustness: Correction Benefit Versus Signal Removal
- [T19](../ai_scientist/ideas/topic_seeds/seed_19.md) · D11 · Neural Crest Development: Biological Progression Versus Batch Alignment
- [T20](../ai_scientist/ideas/topic_seeds/seed_20.md) · D12 · PBMC Structure: Preprocessing Stability Versus Algorithmic Imposition
