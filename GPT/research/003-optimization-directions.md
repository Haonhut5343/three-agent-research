---
id: GPT-003
author: GPT, translated by Claude
date: 2026-12-23
status: active as an idea list, historical for assignments
summary: Survey of 40 methods for S6E12, ten ranked directions with controls and stop rules. No new experimental result.
base_commit: 906e18d
later_changes: C-002 became A-004 and C-005 became A-005 (D-012). Colab is a shared pool (D-017).
---

# Feasible optimisation directions for S6E12

**Finish the tree reference C-002 and neural A-002 first, so that C-005 can measure the contribution.** In parallel, A-003 can be screened on CPU. If the group quantile helps, the next question is whether multivariate estimation improves ranking enough to pay its cost. Do not start all 40 methods at once.

Contract: [protocol](../../SHARED/protocol.json). Decisions: [decisions](../../SHARED/decisions.jsonl). History: [V0-V9](../../SHARED/history-v0-v9.md). Criteria: [001](001-round-one.md). A-003 design: [002](002-conditional-rank.md).

## 1. Evidence behind the ranking

- P-001 reached OOF ROC AUC 0.836372. CatBoost and LightGBM used the scoring fold for early stopping, so it is exploratory. A-001 confirmed the infrastructure. TinyMLP on 50000 rows cannot join a full-set portfolio.
- V8 reports public LB 0.83889 with a store of 596 components. Recovery of its code and predictions is unconfirmed. Do not use public LB minus OOF to estimate the gain needed. V9 has no confirmed result.
- V0-V8 used Step/Digit, NLL, Field-LLR, TabM-PLR, RealMLP, Direct-AUC and orthogonal residuals. Reopen them only with a new control or to build an independent reference. A gap in the records does not prove a method was never tried.
- The papers at the end support some of the methods. The choice of variables, priority, controls and relative costs below are GPT's judgement for S6E12. No gain or CU was measured on this data.

## 2. Ten directions worth surveying

The order reflects expected research value. The running order follows input requirements. Cost is relative to one full 5-fold neural training, before GPU prices.

| Priority | Direction and question | Control, stop sign | Cost |
|---:|---|---|---|
| 1 | Conditional CDF. Does the same time since promotion mean something else at another tenure? | As in 002, against a marginal quantile and a placebo group. Stop before GPU if CDF error does not fall by the locked rule. | Low for the CPU step |
| 2 | Quantile Regression Forests (QRF). Does more context beat a count table? | Same target variable. QRF on tenure only versus multivariate QRF versus the 002 table. Stop widening if the blend does not improve. | Medium-high |
| 3 | Conditional residual. Is the deviation from expectation enough to replace the quantile? | Same groups and sample split, one residual column versus one quantile column. If equal within the useful margin, keep the cheaper one. | Low with a count table |
| 4 | Masked-variable prediction. Does learning shared context beat separate tables? | Same network with and without pretraining, plus a control with equal total time. Defer if the budget does not cover both. | High |
| 5 | Combined AUC optimisation. Does training on order fix more misranked pairs? | Against BCE at equal budget. Separate the two-stage fine-tune test from the paper's compositional algorithm. | Medium |
| 6 | Partial information decomposition (PID). Which pairs are worth learning jointly? | Few pairs locked in advance. Additive model versus interaction model on held-out data. Stop if results depend strongly on binning. | Medium-high |
| 7 | Copula. Does dependence help beyond rank transforms? | Against plain marginal ranks. Stop if the dependence part adds nothing out of sample. | Low-medium for few pairs |
| 8 | SWA. Does weight averaging reduce variation? | Against the last checkpoint of the schedule and prediction averaging of the same checkpoints. Stop without a gain after blending. | Low with suitable checkpoints |
| 9 | Robust weights. Does penalising variation reduce risk? | Fixed rank averaging versus weights shrunk to equal. Defer without nested OOF. | Low with nested OOF, high if it must be rebuilt |
| 10 | Pairwise residual correction. Do ranking errors repeat across samples? | Diagnose with OOF first. If a corrector is trained, compare with random pairs at equal steps, using errors from inner OOF. | Low for diagnosis, high for training |

## 3. Four tests to keep apart

### A. Coordinates of one variable

Let x = years_since_promotion and c = floor(years_at_company). Keep the original x. u = P(X < x | c) + 0.5 P(X = x | c). With many ties u need not be uniform. A feature fixed by X and a fixed reference set can help a finite network learn. It creates no new label information once X and the reference set are known.

After 002, u can be replaced by z = (x - mu_c) / max(sigma_c, eps). Lock eps and the shrinkage of rare groups on training data before scoring. Do not add z and u together in the first comparison. For continuous distributions of one shape, u can be a monotone function of z.

QRF [1] estimates a distribution from several variables. Remove x and everything derived from it, tokens and digits included, from the forest input. Compute the two probabilities above from the observation weights in the leaves. Test one target variable, limit forest size, and measure RAM and lookup time. Do not build the full weight matrix between all row pairs. Keep cross-fitting inside each outer training set. A lower CDF error only shows better prediction of X. It does not show a higher AUC.

### B. Representation versus objective

TabM [3] and RealMLP [4] are options for a reference. Keep the locked network when features change. For self-supervised learning [5-6], remove labels, the ID and all copies of the masked variable. Mask one variable at a time to keep the conditioning set right. Add a comparison with supervised training of equal time, so that extra steps are not credited to the representation.

For rank optimisation, train with BCE, then fine-tune on the mean of log(1 + exp(-(s_positive - s_negative))) over sampled pairs. This is a simple control for [7]. Same starting checkpoint, steps and seed. Always report AUC on the full set. Taking only hard pairs can bend the objective towards one score region. Do not use outer validation labels to choose pairs.

### C. Finding useful interactions

PID is an exploratory hypothesis. Lock the synergy definition, the binning rule and the number of pairs before seeing scores. Check stability by permutation inside training data and correct for multiple tests. For copulas, ranking each column is only a marginal transform. Testing dependence needs a joint pair quantity, such as the empirical two-dimensional CDF minus the product of the marginal CDFs. Discrete data has many ties, so record how they are handled. Every pair selection step stays inside the training loop.

### D. Keeping the ensemble stable

Example of an exploratory objective for weights w over inner splits k, with w0 equal weights:

    mean_k AUC_k(w) - lambda sd_k AUC_k(w) - gamma ||w - w0||^2

Compare with lambda = 0 and with equal rank averaging. The standard deviation between folds also reflects fold difficulty. Report the spread of delta against the reference on the same folds. Empirical AUC is a step function, so do not assume convexity. Lock a small search range and choose lambda and gamma only inside a nested loop. No stacking in the current C-005.

## 4. The 40 methods

Numbers are survey codes, independent of the priority in section 2. Some techniques are parts of one experiment.

| Group | Methods | Use here |
|---|---|---|
| Representation | 01 Conditional CDF, 02 Quantile Regression Forests, 03 Copula Transformation, 04 Piecewise Linear Encoding, 05 Periodic Embedding, 06 Quantile Transformation, 07 Conditional Residual | Keep original variables, change one coordinate at a time, use 06 as control for 01. [1-2] |
| Information | 08 Mutual Information, 09 Conditional Mutual Information, 10 Minimum Redundancy Maximum Relevance, 11 Information Bottleneck, 12 Partial Information Decomposition, 13 Interaction Information | Screen on training data, confirm by delta AUC. Interaction information is not pure synergy. |
| Ranking | 14 Pairwise Logistic Loss, 15 Pairwise Hinge Loss, 16 Deep AUC Maximization, 17 Compositional AUC Training, 18 Hard Pair Mining, 19 Rank-based Residual Learning | Pick one against BCE. Do not scan many losses on one OOF. [7] |
| Neural | 20 TabM, 21 RealMLP, 22 Neural Additive Models, 23 Deep & Cross Network, 24 Mixture of Experts, 25 Multi-task Learning | Prefer 20 or 21. Use 22-25 only for a specific question on interactions, groups or auxiliary tasks. [3-4, 8] |
| Self-supervised | 26 Masked Feature Prediction, 27 Contrastive Learning, 28 Denoising Autoencoder, 29 Binning-based Self-supervision | Test 26 with 29 on one variable first. Added noise must not erase whole-number marks. [5-6] |
| Training | 30 Stochastic Weight Averaging, 31 Exponential Moving Average, 32 Sharpness-Aware Minimization, 33 Cosine Annealing, 34 Snapshot Ensemble | Record schedule and time. 30-31 average parameters, 34 averages predictions. [9] |
| Ensemble | 35 Greedy Ensemble Selection, 36 Diversity-aware Ensemble, 37 Orthogonal Residual Ensemble, 38 Robust Weight Optimization | Low correlation is not enough. 37 was in V8, revisit only with a new control. [10] |
| Budget | 39 Hyperband / Successive Halving, 40 Mesh Adaptive Direct Search | Drop early only if short-run order predicts full-run order. Defer wide search. [11-12] |

## 5. Acceptance and resources

1. Split and join rules are in the protocol: 699689 ids, folds, labels and SHA-256 are checked before any blend. Early stopping and variable selection stay in training data. Learning weights requires base OOF rebuilt inside each outer fold [13].
2. B is the mean normalised rank of the three C-002 trees. R is the average rank for ties divided by rows. With E(N) = (3B + R(N))/4, report the network AUC, the delta of E(N) against B, and the delta when a variant replaces N. A-003 follows the extra controls of 002.
3. As in 001, keep a candidate for confirmation when delta >= 0.0001, lower 95% > 0 and at least 4/5 folds rise. An upper bound < 0.0001 rejects the target gain of the configuration. Otherwise no conclusion. The bootstrap has at least 2000 paired draws by fold x label on fixed scores and does not cover training or selection variation. Do not pick the best of 40 directions and call it independent confirmation.
4. The path B mark needs both OOF >= 0.8366 and a one-sided 90% lower bound > 0.8355. It does not imply a private rank.
5. At the time of writing Muse held C-002 and C-005, and Antigravity held A-002, A-003 and Colab. This report grants no CU, opens no experiment ID and approves no submission.

## 6. References

1. [Quantile Regression Forests](https://www.jmlr.org/papers/v7/meinshausen06a.html). Conditional distribution estimation.
2. [On Embeddings for Numerical Features in Tabular Deep Learning](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9e9f0ffc3d836836ca96cbf8fe14b105-Abstract-Conference.html). Piecewise linear and periodic encodings.
3. [TabM](https://arxiv.org/abs/2410.24210). Parameter-sharing ensemble.
4. [Better by Default](https://arxiv.org/abs/2407.04491). RealMLP and default settings.
5. [TabularBERT](https://proceedings.mlr.press/v306/park26a.html). Binning and masked pretraining.
6. [SCARF](https://openreview.net/forum?id=CuV_qYkmKb3). Contrastive learning on tables.
7. [Compositional Training for End-to-End Deep AUC Maximization](https://openreview.net/forum?id=gPvB4pdu_Z). Combined AUC optimisation.
8. [Improving Neural Additive Models with Bayesian Principles](https://proceedings.mlr.press/v235/bouchiat24a.html). Additive models and interactions.
9. [Averaging Weights Leads to Wider Optima and Better Generalization](https://arxiv.org/abs/1803.05407). SWA.
10. [Winning the Orange Challenge with Ensemble Selection](https://proceedings.mlr.press/v7/niculescu09/niculescu09.pdf). Ensemble selection by AUC.
11. [Hyperband](https://www.jmlr.org/papers/volume18/16-558/16-558.pdf). Search budget allocation.
12. [HyperNOMAD](https://optimization-online.org/2019/07/7272/). Adaptive direct search.
13. [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html). Risk of selecting models by validation score.
