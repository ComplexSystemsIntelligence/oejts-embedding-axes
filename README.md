# Language-model embeddings of bipolar questionnaire items anticipate how well new items separate respondents

[![Results dashboard](https://img.shields.io/badge/results-dashboard-1f2a36)](https://complexsystemsintelligence.github.io/oejts-embedding-axes/)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ComplexSystemsIntelligence/oejts-embedding-axes/blob/main/oejts_axes_v2.ipynb)

Data, code and results for the manuscript by **János Abonyi, Péter Tombor and Éva Bodnár** (University of Pannonia), currently under review at *Scientific Reports*.

Language-model embeddings are increasingly used to examine questionnaire content before any responses are collected. This study asks whether the oppositions that define a bipolar instrument correspond to directions in embedding space that predict how new candidate items behave empirically. Four axes are estimated from the 32 bipolar items of the Open Extended Jungian Type Scales (OEJTS 1.2) and oriented by the published scoring key; no response data enter the estimation. The projections of 260 held-out candidate items onto these axes are compared with the group differences that the instrument's public development archive records for them.

**Interactive results:** <https://complexsystemsintelligence.github.io/oejts-embedding-axes/>

## Main results

With Gemini Embedding 2 as the primary model, the axis projections of the held-out items correlate with the recorded group differences at Spearman ρ = 0.80 (Introversion–Extraversion), 0.62 (Sensing–Intuition), 0.76 (Feeling–Thinking) and 0.76 (Judging–Perceiving). The axes identify the dominant dichotomy of 62% of the clearly dominated items, against 29% under permutation. The signal depends on the keyed bipolar contrast: single-text variants, data-driven components and an Osgood-type evaluative axis do not reproduce it, and shuffling the key-based polarities removes it. The alignment holds across anchor templates and resampling of related items. An open-weight encoder (Qwen3-Embedding-8B) gives nearly the same predictions, and so do axes built from matched pairs that two independent language models wrote from pole descriptions alone. The criterion is internal to one development archive, and the results concern item texts rather than persons.

## Contents

| Path | Content |
|---|---|
| `oejts_axes_v2.ipynb` | Executed analysis notebook. Every step (parsing of the archive, embeddings, axis estimation, all analyses, figures, tables and the numbers quoted in the manuscript) is in readable code cells with visible output. |
| `outputs/oejts_data/` | Archived OEJTS development page, parsed screening table, defining items and provenance record |
| `outputs/embeddings/` | Cached embeddings for four models and four anchor templates, evaluative pairs and synthetic pairs. Each file stores its input texts and model signature. |
| `outputs/generated_contrasts/` | Synthetic contrast pairs of both generator arms, with verification annotations, protocols and raw model responses |
| `outputs/tables/` | All result tables as CSV |
| `outputs/figures/` | Main and Supplementary figures (PDF and PNG) |
| `outputs/results_macros.tex` | LaTeX macros holding every number quoted in the manuscript |
| `outputs/si_tables.tex` | Supplementary Tables S1–S22 |
| `dashboard/build_dashboard.py` | Builds the interactive results page in `docs/` from `outputs/tables/` |
| `docs/` | The results dashboard served by GitHub Pages |
| `first_submission/oejts_axes.ipynb` | Notebook of the first submission, kept for reference |

## Reproducing the results

```bash
git clone https://github.com/ComplexSystemsIntelligence/oejts-embedding-axes
cd oejts-embedding-axes
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute oejts_axes_v2.ipynb --output oejts_axes_v2_rerun.ipynb
python dashboard/build_dashboard.py
```

In Google Colab, open the notebook with the badge above and run all cells; the first cell clones this repository and installs the requirements. With the cached files in `outputs/`, a full run takes about one minute on a laptop CPU and makes no paid API calls. The open-source encoders (BGE-M3, all-mpnet-base-v2) are downloaded once from the Hugging Face Hub at pinned revisions.

API keys are needed only if a cached artefact is deleted or its inputs change:

* `GEMINI_API_KEY`: Gemini Embedding 2 and the first synthetic arm (Gemini 3.5 Flash)
* `AI_GATEWAY_API_KEY`: Qwen3-Embedding-8B embeddings and the second synthetic arm (Mistral Large 3, verified by DeepSeek-V3.2), through an OpenAI-compatible gateway (`https://ai-gateway.vercel.sh/v1`)

Keys are read from environment variables or Colab secrets and are never written to disk. Set `CFG.FORCE_REEMBED = True` or `CFG.FORCE_REGENERATE_CONTRASTS = True` to rebuild the caches from scratch. Regenerated synthetic pairs may differ slightly from the archived ones, because hosted models are not guaranteed to be deterministic even with fixed seeds.

The Warriner, Kuperman and Brysbaert (2013) valence norms are downloaded from the publisher's supplementary material at the first run and stored in `outputs/external/`; they are not redistributed here.

## Notebook structure

1. Setup, imports, configuration and API clients
2. OEJTS defining items and parsing of the development table, including the group sizes behind each criterion cell
3. Composition, distribution and reliability of the held-out criterion
4. Embedding of all anchors with four models (Gemini Embedding 2, Qwen3-Embedding-8B, BGE-M3, all-mpnet-base-v2) under four templates
5. Axis estimation, leave-one-out influence, bootstrap stability and the Gram matrix
6. Criterion alignment, association matrix, Williams tests of diagonal dominance, HTMT-type ratio, multivariable partial correlations and score-level covariance
7. Dominant-dichotomy classification, permutation tests and threshold sensitivity
8. Template sensitivity, cross-model agreement and label-free model diagnostics
9. Ablations and structured null models: single-anchor, single-pole and SQuID-style baselines, PCA/ICA axes, subsets of defining items, shuffled polarities, mismatched anchors, random directions
10. Evaluative controls: Osgood-type evaluative axis and valence norms
11. Orthogonalised and criterion-supervised (oblique) directions
12. Cluster-aware resampling
13. Use in item development
14. Two synthetic arms
15. Figures, result tables, LaTeX macros and Supplementary Tables

## Citation

If you use this code or data, please cite the paper (citation details will be added on publication) and this repository; `CITATION.cff` gives the metadata.

## Licences

Analysis code and the dashboard builder are released under the MIT licence (`LICENSE`). OEJTS items, the archived development page, the parsed screening table and outputs that reproduce item text are © openpsychometrics.org and are redistributed under CC BY-NC-SA 4.0 (`OEJTS_LICENSE.md`).

## Authors and affiliations

* János Abonyi (corresponding author, abonyi.janos@mk.uni-pannon.hu; ORCID [0000-0001-8593-1493](https://orcid.org/0000-0001-8593-1493)): HUN-REN–PE Complex Systems Monitoring Research Group, University of Pannonia; Human- and Society-Centered Artificial Intelligence Research Network, University of Pannonia
* Péter Tombor: HUN-REN–PE Complex Systems Monitoring Research Group and Department of Process Engineering, University of Pannonia; Human- and Society-Centered Artificial Intelligence Research Network, University of Pannonia
* Éva Bodnár: Institute of Psychology and Mental Health, Faculty of Humanities, University of Pannonia; Human- and Society-Centered Artificial Intelligence Research Network, University of Pannonia

## Funding

This research was supported by the National Research, Development and Innovation Office (NKFIH) of Hungary under grant ADVANCED_26 – 157695.
