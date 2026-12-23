---
id: GPT-001
author: GPT, translated by Claude
date: 2026-12-23
status: active for criteria, historical for assignments
summary: Tests whether a neural model corrects pairs that three tree models rank wrongly, and fixes the decision rule.
base_commit: 282c781
later_changes: C-002 became A-004 and C-005 became A-005 (D-012). The token test was rejected in A-004.
---

# Round 1: can a neural model correct pairs that three tree models misrank?

## Evidence and limits

The [V0-V9 history](../../SHARED/history-v0-v9.md) and [current results](../../SHARED/results.json) show 596 V8 models whose portfolios have rank correlation above 0.99994. The marginal gains of N (+8.3 per million) versus T (-0.7 per million) in Phase 2G suggest trying a neural model before adding tree seeds. The current store has only three tree families, so that gain cannot be carried over as is. V8 public 0.83889 and the exploratory V9 CV do not measure the distance from P-001 to the Top 5%.

[Muse 003](../../CLAUDE/research/003-c001-audit-result.md) set the verification base. C-001 found that 23.56% of years_at_company values are whole numbers. High frequency does not prove a jump in conditional probability. monthly_income has 5446 levels and 293 test rows with new values, so unknown tokens need a rule. Q0 gives no reason to change the split. It does not rule out every distribution shift.

Keep the cautious reading of [005](../../CLAUDE/research/005-theory-after-refutation.md) instead of the mechanism inferred in [004](../../CLAUDE/research/004-hypothesis-optimization.md). Approximate the logit by a sum of univariate effects, some pair interactions and a residual. The decomposition depends on representation and penalty. Distance to a fixed source is also a function of x. An AUC gain can come from lower estimation error. It does not identify source memorisation or a limit on interaction order. To reopen the source hypothesis: verify the original set, control the number of searches, and beat a cost-matched placebo.

The [Antigravity proposal](../../ANTIGRAVITY/research/001-compute-infra-and-s6e12-strategy.md) is operationally feasible according to A-001. TinyMLP on 50k rows did not measure added value on the full set. Do not infer L4/A100 cost from the rounded CU difference on T4.

## Two tests locked in advance

ROC AUC is the share of correctly ordered Yes-No pairs, with half a point for ties. So delta AUC equals the share of pairs fixed minus the share broken, with the matching tie correction. Low correlation may only reflect noise. In A-001, blending logistic and LightGBM gave 0.833963, below LightGBM alone. In P-001, blending gained 0.000440 over LightGBM. The net effect must be measured directly.

1. **Main, A-002 then C-005.** R is the average rank for ties divided by the number of rows, over the whole OOF as in P-001. B is the mean R of CatBoost token, shallow LightGBM and HGB from C-002. For one network N locked in advance, compare the AUC of (3B + R(N))/4 with B. Each family has equal weight. Report the standalone AUC and the delta per fold. Do not rank B again. If only the old P-001 reference is available, mark the result exploratory, because its early stopping saw the scoring labels.
2. **Secondary, C-002.** Compare CatBoost token with CatBoost on raw numbers that keeps the original categorical columns. Same folds, seed, depth, time cap and stopping rule. Report real resource use. If tokens help, next separate step from digit and depth 2 from depth 6. If they fail, stop widening all-column tokens. Do not generalise from one configuration to all interactions.

## Decision rules

- Use the outer fold for scoring only. Fit preprocessing on the training part of each fold. Cross-fit label-based encodings inside it. Fix the number of rounds in advance or choose it on an inner subset. The fold 0 pilot measures resources only. If a pilot score picks the architecture, mark the result post-selection.
- Report a 95% interval for delta from a paired bootstrap stratified by fold and label, same sampled indices on both sides, at least 2000 draws, seed recorded. The uncertainty is conditional on fixed predictions. It misses training variation and dependence between training sets. Do not treat 5 folds as independent. The secondary test only gives direction.
- Keep a candidate for confirmation when delta >= 0.0001, the lower bound is > 0 and at least 4 of 5 folds rise. If the upper bound is < 0.0001, the target gain is rejected in this measurement. Otherwise there is no conclusion: keep the old reference and do not add quota. A new model seed only checks stability. After selection over many trials, evaluate outside the whole selection process before using the word nested.
- Path B needs OOF >= 0.8366 and a one-sided 90% lower bound > 0.8355 with a reproducible trace. Report the 10% bootstrap quantile of the absolute AUC with the limits above. The P-001 bound 0.83544 used an assumed SE. With SE 0.00073 even 0.8366 gives a bound of about 0.83540. Judge the two conditions separately. Reaching this mark does not predict the private rank.
- If stacking opens later, regenerate base OOF inside each outer fold and beat rank averaging by the same rule. Verify B before adding that cost.
