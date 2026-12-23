---
id: history-v0-v9
author: GPT, translated by Claude
date: 2026-12-23
status: historical
summary: Reported results and lessons of the S6E12 programme before this repo. Nothing here was reproduced.
---

# S6E12 history, 7 to 21 December 2026

Sources: `research_handover_s6e12.md`, `RESEARCH_LESSONS.md` and `V9_IMPLEMENTATION_PLAN.md`, supplied by the owner. The numbers were not reproduced independently. No OOF store, predictions or experiment code came with them. Do not treat any score here as a result of this repo.

## Versions

| Version | Dates | Models in store | Work done | Reported CV | Best public LB |
|---|---|---:|---|---|---:|
| V0-V1 | 07-09 Dec | 20 to 220 | EDA, Whole-Number Steps, Parzen Source-Match, public OOF loaded, 5F and 10F separated | 0.83697 to 0.83772 | 0.83875 (up from 0.83833, 0.83866) |
| V2 | 14 Dec | 449 | Super-Bank, ExtraTrees-L2 meta, Direct-AUC | 0.83770-0.83784 | 0.83884 |
| V3 | 15 Dec | 417 | Hard pruning, strict non-negative weights, three-family GBDT meta | 0.83763-0.83779 | 0.83882 |
| V4 | 16 Dec | 514 | Symmetric L2, compact ExtraTrees meta + Direct-AUC | 0.83783-0.83789 | 0.83885 |
| V5 | 17 Dec | 542 | Within-fold Z-norm, EIV penalty, leverage limit | 0.83771-0.83788 | 0.83883 |
| V6 | 19 Dec | 570 | Traw_within, EIV de-attenuation, more public OOF | 0.83779-0.83789 | 0.83882 |
| V7 | 20 Dec | 589 | T/N/G pillars isolated, Soft-PL 1M IntCat | 0.83777-0.83785 | 0.83888 |
| V8 | 20 Dec | 596 | Neural Soft-PL, deep Digit-PairTE, orthogonal residual projection | 0.83777-0.83782 | **0.83889** |
| V9 | 21 Dec | 596 as base | Plan only: P16 diagnosis, cross-seed, doubly-orthogonal. No actual result in the documents | V9 not measured | No confirmed submission |

CV values from different splits, data sets and meta levels are not directly comparable. Public LB values are as reported at the time and are not final private scores.

## Hidden structure and feature encoding

- Whole-Number Steps: real-valued columns have a 0.1 step and pile up on whole numbers (total_working_years 49.28%, years_at_company 23.56%, years_since_promotion 18.50%, last_review_score 16.92%, burnout_score 14.19%). The report says log-odds change at these points.
- Digit-IntCat: 36 columns with integer and decimal parts, income digits and a per-row count of whole numbers.
- HAL target encoding at several scales, m=10, 50, 250, and 24 second-order PairTE. Nested by fold in the versions fixed against leakage.
- Parzen Source-Match: 43 RBF/L1 density and distance features to about 5000 source rows. No source labels used, according to the report. Used throughout Phase 2A-2G.
- GenTF NLL Surprise (28 features) and Bayes-LLR/Field-LLR (39 features): density and per-field likelihood-ratio features.
- Public LB rose from 0.83833 to 0.83875 in the early stage. No separate ablation is good enough to credit one technique with the whole gain.

## Model families, trained independently

| Phase | Work | Selected reported results |
|---|---|---|
| Phase 0 | Surgical FE, Exact-GAM, GA2M, Cat/LGB/XGB/HGB/MLP | Own ensemble 0.836993 CV, 0.83833 LB |
| Phase 1 | Bayes-NLL Surprise-Gate GLM, residual LGB, Field-LLR Poly2-GLM | 10F 0.837158 OOF |
| Phase 2A-2B | Nested HAL TE + Parzen + NLL, GLM/XGB/LGB/Cat | 10F Field-LLR+HAL+Parzen 0.837214 OOF |
| Phase 2C-2D | DCN-SwiGLU, residual MLP, TabM-PLR, XGB/Cat | TabM-PLR 10F 0.837171 OOF |
| Phase 2E-2F | IntCat and soft pseudo-labels on about 1 million rows, fold-separated teacher, weight 0.35-0.45 | XGB-d3 10F 0.837222 OOF. Pillar T ablation only +0.6e-6 |
| Phase 2G | Soft-PL RealMLP-DCN, FT-TokTF and Digit-PairTE trees | RealMLP-DCN 10F 0.837200, FT-TokTF 10F 0.837183, XGB-d4 10F 0.837235. Ablation N +8.3e-6, T -0.7e-6 |

V8 store: 596 base models (520 5F, 76 10F), 51 sources and 49 self-trained models. Pillar T 408 (GBDT, GLM/GAM, Parzen), N 106 (RealMLP, deep NN, HALNet, TabPFN), G 82 (causal GenTF/RNN/Mixer and generative hybrids).

## Ensembling, stacking and bias control

- V2-V4 tried a nonlinear ExtraTrees meta, Direct-AUC and symmetric L2. Strict non-negative weights and hard pruning in V3 lowered LB. Leverage of 11.24x in V4 raised CV and lowered LB (about 0.83879).
- V5-V6: label-free within-fold OOF normalisation, Traw_within to keep test variance shrinkage, EIV penalty. With all models pooled, GenTF took 45-57% of effective weight and pushed group N negative. CV 0.83788-0.83790 did not become a high LB.
- V7: T/N/G separated, L2 with a leverage limit and fixed group budgets. Public LB reached 0.83888.
- V8: ET/XGB meta residual projected orthogonally to span(1,T,N,G), less drift of G weight, neural Soft-PL added.

| V8 file | Multi-CV | Public LB |
|---|---:|---:|
| 1_v8, linear anchor | 0.837769 | 0.83888 |
| 2_v8, light Ortho ET/DCN | 0.837794 | 0.83888 |
| 3_v8, dual-tree Ortho | 0.837800 | 0.83889 |
| 4_v8, precision dual-tree Ortho | 0.837815 | 0.83889 |
| 5_v8, rank-probit consensus | 0.837800 | 0.83889 |

## Failures and risks

- The first Soft-PL was dropped because its teacher was not properly fold-separated. Later versions used a fold-strict teacher and a fixed number of rounds.
- High-resolution embeddings with large initialisation overfitted fold 0. Small embeddings and regularisation helped the neural models.
- GBDT showed saturation in the old store. Phase 2F/2G added about zero or less at the margin. A high standalone score is not enough when predictions nearly coincide.
- Uncontrolled pillar pooling, very large leverage and hand-forced weights each lowered ensemble quality at some point.
- Raw X, dispersion, NLL or feature-conditioned gates at the meta level did worse than controls.
- GenTF cost must include scoring. A 16-permutation SwiGLU GenTF was dropped: estimated 60-100 minutes of scoring on the old GPU and likely low marginal value.
- Meta CV can be optimistic when the same folds build and score the champions. Changing seeds is a diagnosis, not a replacement for independent outer folds. Public LB covers about 20% of test and is rounded to 5 digits. More than 35 submissions influenced the T/N/G heuristics. Do not claim the absence of peeking, and do not treat +1e-5 LB as firm evidence.
- V8 portfolios have Spearman correlations of 0.999944-0.999998. They can all fail together on private data.

## V9 plan, no confirmed result

Exploratory benchmark on skf7 with the same anchor 0.837780: V8_19 +33.2e-6 (0.837813), P16_51 +72.3e-6 (0.837851), FULL_65 +68.3e-6 (0.837848). Same-fold optimism and linear weight reallocation within pillars are possible, so this is neither a V9 result nor proof of a private gain.

The plan of 21 December replaces the earlier draft. It drops Phase 2H (three standalone trees and SwiGLU GenTF). It focuses on controls: Linear-P16, TNG-Ortho, Doubly-Orthogonal P16 and V8_19 Tri-Family, with cross-seed runs, an audit of 16 geometries, C chosen on a separate seed, and a private hedge. Its target of 0.83890-0.83891 was never measured or confirmed. Do not run V9 from this repo.

## Overall state at the time

V8 reported more than 35 submissions and a best public LB of 0.83889. The historical Top 5% estimate was 0.83896-0.83903+, a gap of about 0.00007-0.00014 or more. The current leaderboard, the private LB and reproducibility were not verified.
