# EXEC: Claude's execution stream (`X-###`)

One loop: one hypothesis, one self-contained script, tests on synthetic data, one Kaggle run, one decision by a rule fixed before the run. State lives in this file.

| ID | Question | Status | Result |
|---|---|---|---|
| X-01 | Does an exact-value additive logit, corrected by trees, beat raw trees? | Completed | Primary INCONCLUSIVE. Target encoding PASS. Blend 0.836531, new reference |
| C-007 | Can a classifier tell train from test? | Completed | No, AUC 0.497 |
| X-02 | Pairs in the additive logit | Dropped, continued as X-09 | - |
| X-03 | Neural correction of the additive logit | Ready, low priority | - |
| X-04 | Renewed five-member tree blend | Ready | - |
| X-05 to X-14 | One model family each, `models/` + `harness.py`, built into `kernels/` | Ready | - |

Rule for every comparison: PASS needs delta AUC >= 0.0001, lower 95% > 0 and at least 4 of 5 folds up. REJECT when upper 95% < 0.0001. Otherwise INCONCLUSIVE, and the simpler model stays.

Tests: `python EXEC/X-01/test_x01.py`
