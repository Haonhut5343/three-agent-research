---
id: C-R005
author: Muse, translated by Claude
date: 2026-12-21
status: active for theory, historical for schedule
summary: Theory that survived four rounds of critique, buildable specification and queue. Replaces H***. Promises a clean self-built portfolio, not a Top 5% place.
later_changes: Premise 1 was weakened by A-004, where CatBoost with all columns tokenised lost to raw CatBoost in 5 of 5 folds.
---

# Theory and final programme after four rounds of critique

This version applies six changes from round 3, local simulations by both sides and four packaging clarifications from round 4. The critic withdrew the objection in round 4 with a limit: enough for G0/Q0/P-001 on path B and tiered path A if artifacts remain. It does not guarantee a Top 5% place. No training on real data was done while writing.

## 1. Goals and defaults

- **G0 before any quota.** Proposed limit 23/12/2026 23:59 Vietnam time. If the owner is absent, wait and spend nothing. Absence is not consent.
- **Path A, tiered by remaining artifacts.** Only V8 test predictions: rank-blend with a new model and submit one check with separate approval. With OOF: stack under leverage control. With code: full improvement. The original source set and current leaderboard threshold belong to the inventory.
- **Path B succeeds** when the self-built portfolio reaches OOF >= 0.8366 **and** the lower bound of the 90% interval exceeds 0.8355, with a full reproducible trace. Use the word nested only when all selection is inside the nested loop. Otherwise call it post-selection OOF and report the expected winner's curse. 0.8366 is a community reference, not a significance gate.

## 2. Theory that still stands

- The exact-value or whole-number-step representation is the strongest premise. Lookup tables for staircase score columns are less noisy than the income column (local simulation: median logit SE about 0.06 at 200000 rows). The variance problem sits in monthly_income.
- The pair-interaction ceiling and deep-tree saturation are design constraints that still need a depth control.
- The remainder after an additive + pair model is called the **unmodelled nonlinear residual**. Give it no generator mechanism unless it beats a budget-matched placebo. For source memorisation, also require the original set to be found by a distance test with controlled search. R1 and R3 are two representations of the same logit.
- Honest statistics: single AUC SE about 0.00073, public 0.00248, private 0.00124. Local gate simulation: the first Holm gate with fold-dependence correction has about 59% power at a true delta of 1.7e-4 and 3.7% at 5e-5. Deltas below 1e-4 are inconclusive. Decide there by expected utility written in advance. Selecting pairs from 351 candidates under the null gives a mean max |z| of 3.14, so FDR or sample splitting is mandatory.

## 3. Specification with existing libraries

No custom fitter: no ANOVA backfitting to 1e-6, no orthogonal step+digit+smooth projection (round 3 simulation: projection leaves 0-19.5% of the smooth norm), no r(x) projection in prediction mode, no two penalty regimes that both claim to be clean. Use one penalty point chosen by nested CV inside the training fold. Record residual contamination and lower the mechanism claim accordingly.

| Component | Specification |
|---|---|
| CatBoost token | All 27 columns categorical, symmetric trees, settings from community precedent, several seeds |
| RealMLP/TabM token | Embeddings of exact value or integer + decimal part, income bins, target encoding in fold. Only if the library exists on Kaggle |
| Shallow GBDT | LightGBM/XGBoost at low depth on original features, for diversity and control |
| Research GA2M | One-hot logistic on exact values for low-cardinality columns, step+digit for staircase columns, smooth log for monthly_income, pairs through FDR. Existing library or L2 logistic on a sparse matrix |
| Blend | Rank mean and leverage-limited logistic stack, report both |

## 4. Final queue

| ID | Work | Note |
|---|---|---|
| G0 | Tiered artifact inventory, source set, leaderboard threshold, choose path A or B | Before any quota |
| Q0 | Three cheap checks: ID/row-order signal, near duplicates train-test, seed-averaging curve of one strong model | Minutes to one session. Can change every CV assumption |
| P-001 | Path B portfolio: three strong families, 5 folds, several seeds, rank blend or stack | Central experiment |
| C-002b | Budget-matched representation: raw vs token vs step+digit. CatBoost depth 1-2 vs 6 | Only comparisons that change the portfolio |
| C-003 | At most 40 historical candidate pairs, permutation FDR by score test | Only pairs passing FDR enter the GA2M |
| C-004 | One density branch vs one budget-matched placebo, prediction mode | Interpret only if it beats the placebo |
| C-005 | Stack and scale alignment. Nested cost includes regenerating base OOF | Only after P-001 has a portfolio |

Cut: C-006 residual tests of all pairs/triples, copula significance tests, four density branches with two regimes, the custom GA2M fitter. C-002a keeps only the decimal-digit profile and a controlled search for the original set, merged into G0/Q0.

## 5. Schedule by approval points

| Date | Work | Approvals |
|---|---|---|
| 22/12 | G0 inventory, Q0, package P-001 | 1 batch |
| 23/12 | G0 limit, P-001 first family | 1 batch |
| 24-25/12 | P-001 seeds in the background | 0 |
| 26/12 | First portfolio, C-002b if it still changes a decision | 1 batch |
| 27/12 | Short C-003/C-004, failure buffer | 1 batch |
| 28/12 | C-005 stack, package submission notebook | 1 batch |
| 29/12 | Freeze portfolio | 0 |
| 30/12 | Choose 2 final submissions if approved | 1 decision |
| 31/12 | Deadline 23:59 UTC | 0 |

If more than a day late, cut C-004 first, then C-003. Never cut P-001, Q0, the statistical gates or the reproducible trace.

## 6. Status of the claims

The programme promises neither a Top 5% place on path B nor anything on path A without artifacts. It promises a self-built portfolio with clean evidence. Decisions below statistical resolution are recorded as utility decisions.

## 7. Packaging clarifications from round 4

1. P-001 starts only after G0 fixes path B or the owner approves the batch. After the G0 limit without approval, P-001 waits.
2. G0 records an explicit decision on public OOF and predictions. Skipping them must be a written choice.
3. GA2M pair tables have at most 10000 cells per pair. monthly_income is excluded from GA2M pair candidates. The FDR score test of C-003 must pass a cheap type I error simulation before its q-values are trusted.
4. Blend rule written in advance: a stack replaces the rank blend only if the paired delta leaves the inconclusive zone (1e-4 or more, interval excluding 0 by the decision SE). Otherwise keep the simpler rank blend. Do not choose the higher OOF after seeing the numbers.
