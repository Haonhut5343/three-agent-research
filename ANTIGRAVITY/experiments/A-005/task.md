# A-005 — Portfolio evaluation & blending (replaces `C-005`)

- Stage `A-005.base`: Evaluate `E(N) = (3 * B + R(N)) / 4` against tree baseline `B = (R(catboost_token) + R(lgbm_shallow) + R(hgb_ordinal)) / 3` (do NOT re-rank `B`).
- Validation: verify every private OOF (`id,fold,y,p_yes`) has 699,689 rows, unique aligned IDs, matching labels/folds, finite probabilities in `[0, 1]`, and identical SHA-256 `split_digest`.
- Bootstrap: paired stratified bootstrap (`2000` replicates, `seed=2031`, `fold x y` 10 strata, identical resampled indices across contrasts).
- Decision rules (`SHARED/handoff.json`):
  - Gate pass: `delta >= 0.0001` and `lower95 > 0` and `positive_folds >= 4`.
  - Reject target: `upper95 < 0.0001`.
  - Otherwise: `inconclusive`.
  - Path B portfolio aspiration: `OOF AUC >= 0.8366` and one-sided `lower90 > 0.8355`.
- Execution: local CPU on persistent VM (0 Colab CU).
- Stages `A-005.mc` and `A-005.final` wait for `A-003.mc` and `A-003.p`.
- Submission: not allowed (`submission_approved = false`).
