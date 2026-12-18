# Whole-paper polishing

Before editing sentences, identify the paper's main evidence-supported claim.
Reverse-outline the existing paragraphs: each topic sentence must advance that
claim, and each paragraph must contain evidence or explanation for its topic.
Weaken or remove claims without support in the provided artifacts, especially in
the title, abstract, and introduction. Preserve reported effects, confidence
intervals, sample units, multiplicity corrections, and negative findings.

## Section logic

- Title: name the actual finding or investigated question without exaggerated
  novelty, causal language, or a claim stronger than the results.
- Abstract: one continuous paragraph covering the specific question, why it
  matters, design and independent sample unit, principal measured finding, and
  its scope. Avoid unexplained abbreviations and generic deep-learning openings.
- Introduction: biological context and knowledge gap, the question tested,
  approach, and supported answer/contributions. Do not require a new architecture,
  superiority claim, or methodological novelty in an observational study.
- Related work: organize verified literature by relevant biological question or
  methodological approach. Compare assumptions and scope accurately; distinguish
  cited knowledge from findings of this study. Do not impose a citation quota.
- Methods: explain the actual data, exclusions, preprocessing/count source,
  representation, comparison, inference unit, train/test separation, covariates,
  and resampling. Include parameters only when recorded. Identify transductive
  designs honestly; do not claim unseen-cohort deployment if integration saw it.
- Results: organize by questions and supported findings rather than execution
  chronology. Start each paragraph with its finding, give relevant quantitative
  support and uncertainty, then interpret within the measured scope. Discuss
  patterns rather than reciting every table entry. Do not invent pathways,
  clinical associations, independent replication, or validation experiments.
- Discussion/conclusion: answer the question, relate the supported finding to
  biology or methodology, and explain limitations that change interpretation.
  Label future work as future work. Retain limitations even for positive results.
- Appendix: reproducibility details, secondary analyses and complementary figures
  already supported by the evidence; no duplication or new experiments.

## Paragraph and sentence editing

Give each paragraph one message, stated early. Introduce necessary terms before
using them; connect familiar information to new information. Keep subjects near
verbs, replace vague pronouns with specific nouns, and use verbs for actions.
Correct grammar, punctuation, articles, and ambiguous terminology. Prefer plain,
precise academic English to inflated vocabulary or mechanical transitions.
Use formal prose without contractions. Leave clear sentences alone.

Preserve mathematical meaning and LaTeX citation/reference commands. Define
reused abbreviations at first use in the body and use them consistently; avoid
introducing abbreviations for one-off terms. Preserve canonical tool names such
as scVI. Keep the abstract readable without acronym overload.

Use connected paragraphs rather than itemized body text. A concise contributions
list is optional. Do not add bold/italic emphasis for rhetorical effect; preserve
venue-mandated typography and legitimate scientific notation (including gene
symbols). Do not import theorem boxes, model macros, or new packages unless the
paper actually needs them. Reduce repetition before removing scientific detail
to fit the page budget. Do not shrink the mandated font or margins.
