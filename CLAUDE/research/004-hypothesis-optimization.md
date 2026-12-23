---
id: C-R004
author: Muse, translated by Claude
date: 2026-12-21
status: superseded by 005
summary: Three-part logit hypothesis H* (exact-value tables, few pairs, hidden generator component), closed directions and a gated experiment queue. Theory only.
---

# Hypothesis before experiments: from EVAP to a three-component model

Pure theory: no browser, no Kaggle, no training. Inputs: the brief, the V0-V9 history, C-001, and an earlier critique of EVAP from the Solare programme.

## 1. Known and unknown

Known, with direct evidence:

- Task, ROC AUC, deadline 31/12/2026 23:59 UTC, 5 submissions per day, 2 final picks, external data allowed under conditions (C-001 against the official page).
- Data: train 699689 x 29, test 299867 x 28, 27 features, 17.7918% positive, nothing missing, no duplicate or shared IDs, no unseen test values in categorical columns.
- Signal structure according to V0-V8 and the community: whole-number steps, exact tokens beat raw numbers, pair interactions are real, three-way interactions are almost absent, deep trees and domain feature engineering saturate or hurt.

Unknown, not to be inferred:

- Artifacts of the old programme. No OOF, predictions, 596-model store or code in this repo. V8 0.83889 cannot be reproduced or improved directly here. V9 is not assigned to this repo.
- The current Top 5% threshold. 0.83896-0.83903+ is a historical estimate.
- Identity and usage rights of the source set of about 5000 rows behind Parzen Source-Match and GenTF.
- Official assignments, still empty at the time.

## 2. Central hypothesis H*

EVAP says the logit is a sum of exact-value lookup tables plus a few pairs. The history forces a third component. Density features to the source set (Parzen) and generative models (GenTF, pillar G) contributed persistently. A purely additive function of observed values does not explain why distance to source rows carries label information.

```text
logit P(attrition = 1 | x) = b0
  + sum_j f_j(v_j)                  # EXACT-VALUE lookup tables, not smoothed
  + sum_(j,k) in P f_jk(v_j, v_k)   # P small, chosen stably across seeds, never on the evaluation fold
  + h(q(x))                         # q(x): posterior over hidden generator components
                                    # (latent cluster or source), h monotone, strongly shrunk
  + e                               # no notable third-order term; e is label noise
```

Mechanism reading: the synthetic data probably came from a small original population through smoothing or mixing. An observed value is a noisy version of an original value (whole-number step plus decimals), and each row belongs to a hidden component. The old pillars fit: T estimates the first two terms, G the third, N is a flexible estimator of the rest. When pillars were pooled without control, GenTF took 45-57% of effective weight and lowered quality. So h(q(x)) is real but easy to overestimate, and the V8 orthogonal projection disciplined it.

Testable consequences:

1. After fitting the first two terms with an exact-value GA2M, the residual still has density structure: fold-local distance or cluster features add AUC beyond paired noise. If not, the third term is rejected and EVAP is enough.
2. After fitting all three terms, residual tests over all pairs and triples show nothing beyond a null simulation. If they do, H* lacks a term.
3. Three estimators with different bias and the same exact-value representation converge to rank correlation above 0.995, so their ensemble only reduces variance. Spearman 0.999944-0.999998 between V8 portfolios supports this and warns of joint failure on private data.

## 3. Statistical resolution

With 124487 positives and 575202 negatives, the standard error of a single AUC near 0.837 is about 0.00073 (Hanley-McNeil).

- The historical gap of 0.00007-0.00014 is smaller than the error of one validation measurement. Only paired comparisons on the same folds and seeds, with prediction correlation above 0.999, lower the error of a difference to about 0.00003-0.00005.
- Public LB covers about 20% of test (about 60000 rows), with an error near 0.0016. One submission better or worse by 0.0001 is noise. More than 35 past submissions are enough to contaminate heuristics chosen on public.
- V9 same-fold benchmarks (+33 to +72 per million) lie where same-fold optimism lies. They are hypotheses.
- Promotion gate: paired delta above 2 x paired SE and at least 0.00005 for representation or pair changes. Confirm final candidates with repeated CV on another seed and nested stacking, not public LB. A hard +0.00020 gate per step would reject almost every real gain near this ceiling.

If the true edge over the threshold is only about 0.0001 AUC, entering the private Top 5% (80% of test, error about 0.0008) depends heavily on noise. Better hypotheses raise the probability. They do not make it certain.

## 4. Closed directions, reopen only with new evidence

| Direction | Reason |
|---|---|
| HR-domain feature engineering (manual ratios, differences, products) | Controlled tests gave about 0 or less. GA2M and shallow trees already represent it |
| Deep trees, interactions of order three or more | Repeatedly lose to shallow trees. Triple tests do not exceed noise |
| Splines or continuous smoothing as the core | Erase the whole-number steps, which are the measured signal |
| FM, TAN, RFF/kernel, ranking loss as main direction | Wrong representation or mechanism. Weaker than the reference, and blending cannot rescue a 0.0001 gap |
| Hard pruning, strict non-negative weights, large leverage | V3 and V4 lowered LB while CV rose |
| Raw features or gates at the meta level | Worse than controls in the history |
| Pseudo-labels without fold separation, high-resolution embeddings | Caused leakage or first-fold overfit. Only fold-strict, strongly shrunk forms may be reconsidered |
| Model choice by public LB | Public noise exceeds the gap to be judged |

## 5. Gated queue

Ordered by information per machine hour and per approval. One question each, matched control, gate and closing condition written first. Nothing was run in this document.

| ID | Question | Matched control | Gate | If it fails |
|---|---|---|---|---|
| C-002 | How much do exact tokens beat raw numbers on our data? | CatBoost raw vs token, same 5 folds, seed, budget | Delta > 2 x paired SE and >= 0.00005. Expected +0.0005 to +0.0012 | Representation premise is wrong. Stop the queue and revisit H* |
| C-003 | How much do filtered pairs add to a purely additive base? | GA2M singles vs GA2M + 5/10/25 pairs chosen stably in training folds | Pair step > 2 x paired SE. Smallest pair count within 1 SE of the best | Singles are enough. Drop the pair term |
| C-004 | Is h(q(x)) real without the external source set? | Stack C-002+C-003 vs plus fold-local density or cluster features from train | Delta > 2 x paired SE and >= 0.00005 | The third term needs the true source or does not exist. Close self-density |
| C-005 | Do three estimation biases complement each other? Is logit scale alignment needed? | Each single model vs nested logistic stack. Raw stack vs per-fold scale alignment | Stack beats best single > 2 x paired SE | Keep the best single model with seed averaging |
| C-006 | Is any residual structure left after H*? | Residual test of all pairs and triples vs permutation null | Expected negative. This is the test that can reject H* | If clearly positive, H* lacks a term. Reopen that term only |

Cost estimate: C-002 about 25 GPU minutes. C-003 to C-006 mostly CPU, under one machine hour each. The queue fits the deadline of 31/12/2026 if started early.

## 6. Conditions before running

1. Assignments and decisions are fixed, or the owner approves each costly run. Submissions are approved separately.
2. Every run records seed, folds, fold scores, code commit and environment.
3. No artifacts, OOF or predictions of the old programme. Building from scratch has a ceiling, according to community evidence, of OOF about 0.8366-0.8373 and public about 0.8381-0.8387, below the reported V8 mark of 0.83889.
4. Stop the queue when a premise gate fails. Do not widen a parameter grid after seeing results.
