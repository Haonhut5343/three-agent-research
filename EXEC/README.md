# EXEC: Claude's execution stream (`X-###`)

One loop: one hypothesis, one self-contained script, tests on synthetic data, one Kaggle run, one decision by a rule fixed before the run. State lives in this file.

| ID | Question | Status | Result |
|---|---|---|---|
| X-01 | Does an exact-value additive logit, corrected by shallow trees, beat the same trees on raw columns? | Reviewed, ready for Kaggle, not run on real data | - |
| C-007 | Can a classifier tell train rows from test rows? (taken over from Muse, protocol `GPT/research/005-domain-shift.json`) | Tested on synthetic data, ready for Kaggle | - |
| X-02 | Do a few interaction pairs selected inside training folds add to the additive logit plus trees? Includes a random-pair placebo | Tested on synthetic data, waits for X-01 | - |
| X-03 | Does TabM started from the additive logit add to the tree blend? | Tested on synthetic data, ready for Colab | - |
| X-04 | Does a renewed five-member tree blend beat the A-004 blend B (0.836028)? | Tested on synthetic data, ready for Kaggle GPU | - |
| X-05 | XGBoost with step, digit and nested target-encoding features (D1) | Draft | - |
| X-06 | MLP with exact-value embeddings and an additive path (D2) | Draft | - |
| X-07 | Logistic model on field and pair log-likelihood ratios (D3) | Draft | - |

Rule for every comparison: PASS needs delta AUC >= 0.0001, lower 95% > 0 and at least 4 of 5 folds up. REJECT when upper 95% < 0.0001. Otherwise INCONCLUSIVE, and the simpler model stays.

Tests: `python EXEC/X-01/test_x01.py`
