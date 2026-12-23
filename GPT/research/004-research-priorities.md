---
id: GPT-004
author: GPT, translated by Claude
date: 2026-12-23
status: active
summary: Fixes when to invest in multivariate representations and what to do after each A-003 outcome. Written before the experiments.
base_commit: d49f004
later_changes: C-002 became A-004 and C-005 became A-005 (D-012). A-003 CPU screen passed.
---

# When to invest in multivariate representations

**First measure whether context correctly orders more Yes-No pairs that the tree and neural blend still misranks.** Wider cost is worth considering only when the one-variable test shows a gain after blending. The P-001 reference 0.836372 stopped early on the scoring fold. At the time of writing, main had no C-002, A-002 or A-003 result to estimate the gain.

## From question to evidence

1. **Prediction reference.** B comes from the three C-002 trees, N from A-002. By [001](001-round-one.md), E(N) = (3B + R(N))/4 with R the normalised rank. C-005 measures AUC of E(N) minus AUC of B as soon as OOF files on the same split exist. If N is weak, keep it as the fixed control for A-003.
2. **Distribution reference.** By [002](002-conditional-rank.md), keep years since promotion x and add one quantile column. M uses the whole reference set, C uses the tenure group, P uses the permuted group. On Kaggle CPU, C must lower CDF error against both M and P in both cross-fit directions. If it fails, stop this configuration. This only tests the ability to describe x.
3. **Application reference.** When 002 allows, run N_M and N_C first (10 fits for 5 folds) with the same architecture and schedule. Compare E(N_C) with E(N_M). Add N_P (5 fits) for the placebo group only if the main gate passes. Without P, do not replace the reference. Cost includes scoring and session shutdown.

The main comparison needs delta AUC >= 0.0001, lower 95% > 0 and a rise in at least 4/5 folds. An upper bound < 0.0001 rules out the target gain for this configuration. Other cases stay open. Replacing the reference also needs the same gate against E(N) and B, and a positive lower bound against E(N_P). Keep the paired bootstrap and the interpretation limits of 002. Report the path B target of 001 separately.

## Decisions after the test

| Observation | Meaning and next step |
|---|---|
| C beats P but not M | The placebo group may only add noise. Keep the reference and defer QRF. |
| N_C is better alone, but the blended difference is not enough | Check pair contributions as in 002. If precision is lacking, record no conclusion. Do not raise weights to rescue the result. |
| All gates pass, gain only at whole-number x | Test an integer flag first, to check a rounding effect before adding complexity. |
| All gates pass, gain also away from whole numbers | Compare one standardised residual column z with C on the same groups and network. If the lower 95% bound of the blended delta AUC z minus C is above -0.0001 and z is cheaper in real measurement, prefer z for confirmation. |
| Gain after blending and reason to add context | Propose QRF on the same x. Compare the current table, QRF on tenure only and QRF with locked extra context. Only the difference between the two forests measures the value of extra variables. Remove x and all derivatives from the input. Measure RAM, lookup time and the blended delta. |

The residual comes before QRF because it can reuse the counts and separates simple standardisation from distribution shape. Later tests need their own design before running. Decisions made after seeing OOF are exploratory.

If the representation branch stops, keep C-005 and use the existing OOF to count fixed and broken pairs as in 002. Propose a ranking loss only when errors repeat across folds and a BCE control matches the budget. Defer PID, copula, masked pretraining and learned stacking. Consider SWA only with suitable checkpoints and schedule. No new ID or budget is opened here.
