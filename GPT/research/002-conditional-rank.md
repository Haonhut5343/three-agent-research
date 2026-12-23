---
id: GPT-002
author: GPT, translated by Claude
date: 2026-12-23
status: active
summary: Design of A-003, which tests whether a value's position within a tenure group helps a neural model rank Yes above No.
base_commit: 2856e78
later_changes: C-002 became A-004 and C-005 became A-005 (D-012). The CPU screen passed. Machine-readable definition in SHARED/protocol.json, key a003.
---

# When should the same value be ranked differently?

**Keep A-002 as reference N. Open A-003 for a narrow test, CPU first.** Two people with the same years since promotion can hold different positions among people with similar tenure. The question is whether giving the network that position fixes Yes-No order out of sample, including after blending with trees. No causality or generator rule is assumed.

## Why test it, and why narrowly

Fix a reference set D independent of the scored row. With U=g_D(X), P(Y|X,U,D)=P(Y|X,D). The set of functions a finite network learns easily can still change. If the logit contains h(x-m(c)), contours that curve with context c can become a simple threshold on the quantile when the noise has one common distribution. If the signal follows absolute whole-number marks, replacing x by a quantile can destroy it. Always keep x.

For a discrete distribution p in context c, let u(x,c) = sum over t<x of p(t|c) + p(x|c)/2. This is the probability of beating one observation of the same group, ties counting half. By exchanging two observations, E[u|c]=1/2 when p is known correctly. If everyone in the group has the same value, u=1/2 for all. So do not force u to be uniform and do not infer independence from c. Two symmetric tails can share a surprisal while u points in different directions. For a fixed continuous location-scale family, u=F0(z) for the standardised residual z, so adding both can be redundant. With very small variance z is unstable. -log p is sensitive to rare cells and binning.

The [history](../../SHARED/history-v0-v9.md) already has NLL Surprise, Field-LLR, Parzen, Step/Digit, TabM and RealMLP. The point to test separately is **signed order relative to the group**, learned from training X, fed to the base network, and compared with both a marginal quantile and a placebo group. No such control was found in the records. That does not prove it was never done. Do not rebuild a meta-level gate and do not depend on the V8 store. Do not open SVD without a prediction matrix. Prefer group counts over a latent model: easy to check, no GPU.

## A-003: one variable, one context, one column

By [C-001](../../CLAUDE/experiments/C-001/audit-output.json), years_since_promotion has 112 levels and 18.50% whole numbers. Choose x as this variable and c=floor(years_at_company) before seeing scores. Use round(10x) after checking the grid. This approximates F(x|c). F(x|all other X) is not tested. Defer monthly_income (5446 levels, 293 new test rows), burnout, engagement, review and tenure alone. Do not assume x is always below tenure.

1. On the [shared split](../../SHARED/protocol.json), divide each outer training set at random into two halves without using y (seed 730 + fold). Each half looks up tables from the other. Divide outer validation at random into two parts with seed 830 + fold and give each part one table, to match reference size. Do not use the ID as a feature. Fit every table, the marginal quantile included, on the reference half only. If epochs are chosen internally, split again before any fit, or fix the number of epochs.
2. M is the empirical marginal mid-CDF on the reference half. C=(n_below + n_equal/2 + 100 M)/(n_c+100) with counts inside the group. 100 is a fixed shrinkage, not optimised. A new group returns M. A new x uses its insertion position, without clipping to the validation min or max. P uses the same formula after permuting c independently in the reference and query parts (seed 930 + fold, separate streams). P keeps group sizes and breaks the link to the right person. P is shrunk to M and can be noisier than M, so beating P alone is not enough.
3. Kaggle CPU first, X only, outer training fold 0. Hand-check the sample [1,1,3]: M(1)=1/3, M(2)=2/3, M(3)=5/6. Check monotonicity within groups, finite values, no overlap between fit and lookup rows, the unknown-group rate and the distribution of C-M. Measure the mean squared CDF error over 0.1-year thresholds of the reference grid (ordinary CDF with <=, same shrinkage, against the indicator x<=t). Use the same thresholds for all three tables. If C does not lower the error against both M and P in both cross-fit directions, stop this configuration. This screens the ability to describe X. It can miss a benefit for Y. Do not look at a pilot AUC.
4. After the screen passes and budget allows, keep N from A-002 and add exactly one column, M, C or P in turn, at the same position. Lock seed, minibatches, number of steps, regularisation and column handling. Do not add Step/Digit for C alone. If A-002 locked another configuration, keep it and record it. If matching is impossible, do not attribute the difference to the representation.

## Measures and decisions

Use B and R from [001](001-round-one.md) and E(Z)=(3B+R(Z))/4. B is always the three locked C-002 trees, never chosen by result. Blending is private, after the split check. Do not use the A-001 sample or P-001 scores in place of B.

| Question | AUC difference on the same rows |
|---|---|
| Does the neural model help? Original C-005 | E(N) minus B |
| Does the representation help the network? | N_C minus N, with N_C minus N_M |
| Is it worth replacing N in the blend? | E(N_C) minus E(N) |
| Does context help beyond rescaling? Main A-003 test | E(N_C) minus E(N_M) |
| Does the true group beat the placebo group? | E(N_C) minus E(N_P) |

Main A-003 rule, as in 001: delta >= 0.0001, lower 95% bound > 0 and >= 4/5 folds up. An upper bound < 0.0001 rejects the target gain for this configuration. Otherwise no conclusion. Propose a replacement only if it also passes the same rule against E(N) and B, and its lower bound against E(N_P) is > 0. These conditions hold jointly. Do not pick the best comparison. If a control is missing, keep the reference. N need not beat B before C is studied.

Paired bootstrap, 2000 draws, seed 2031, by fold x label on locked scores. Report the 2.5% and 97.5% quantiles. Same samples for every side. The interval is conditional on fixed scores and ranks. It does not cover training variation, selection or re-ranking. Report every arm, failures included. If the hypothesis changes after seeing scores, mark it exploratory and evaluate outside the selection. The path B gate of 001 stays separate.

**Extra diagnosis without training.** For each Yes, count the No rows with a lower score plus half the ties, using two binary searches in the sorted No scores. Take the difference between E(N_C) and E(N_M) and divide by the number of No rows. The mean over Yes must equal delta AUC. Report the weighted contributions of Yes at whole and non-whole x separately and check that they sum to delta. If the gain sits only at whole numbers, test an integer flag next, before extending. Do not pick a subgroup to announce a win. This avoids building more than 71 billion pairs.

## Resources and limits on extension

Count tables and cumulative sums cost O(n+GK) per pass, with G groups and K levels on a consecutive grid. They can be compressed to observed levels with binary search. One float32 column on 699689 rows is about 2.8 MB, 18 columns about 50.4 MB, without copies. The bottleneck is training and scoring. A-002 needs 5 fits. Full A-003 adds 15 neural fits with one seed. It can stop after M and C if the main gate fails, recording that P was not run. Do not use scores to go back and change M or C.

Defer the shared six-head encoder and fusion. Two halves x 5 folds already need 10 encoder fits if shared, with up to six separate masking passes per row at scoring. Masking several variables at once changes the conditioning set. Keeping a digit, token or sum that contains x leaks the variable to be reconstructed. If reopened: mask every derivative, check the out-of-sample distribution, compare with a count table on the same variable, and prove a gain after blending. Failure of the one-variable table does not reject the whole direction.

Antigravity reports setup, fit, scoring, saving and shutdown time, VRAM and the actual CU/hour. Estimate each stage as total session hours x CU/hour plus 20%. Set an automatic time limit and stop before the cap, machine release included. Do not infer price from the rounded A-001 balance. The 1/3/6 CU figures are old proposals and not approved. If time or quota is short, put C-002, A-002 and C-005 first and defer neural A-003.
