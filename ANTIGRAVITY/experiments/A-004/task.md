# A-004 — Leakage-controlled tree baseline `B` and matched token-vs-raw CatBoost contrast (replaces `C-002`)

- Objective:
  1. Build canonical 5-fold tree baseline `B = (R(catboost_token) + R(lgbm_shallow) + R(hgb_ordinal)) / 3` (NOT re-ranked) on `train.csv` (699,689 rows) with strict leakage control.
  2. Run matched secondary contrast: `AUC(catboost_token) - AUC(catboost_raw)` with identical depth (`6`), iterations (`1500`), lr (`0.05`), `l2_leaf_reg` (`3.0`), model seed (`1001`), inner early-stopping split (`StratifiedShuffleSplit` 90/10 inside outer `tr`, seed `2000+fold`), GPU `task_type`, and per-fold time cap (`420s`).
- Canonical split: `scikit-learn==1.6.1`, `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on original `train.csv` order, `Yes=1`, `No=0`, folds `0..4`.
- Leakage control:
  - Categorical vocabularies and unseen-level handling (`"__UNK__"` for CatBoost, `NaN` for LightGBM/HGB) are fitted **strictly inside training folds**.
  - Outer validation fold `va` is NEVER used for early stopping, encoding, or tuning.
  - Model seed `1001` is independent of split seed `42`.
- Execution: Kaggle GPU T4 x2, private script kernel, internet OFF, 0 Colab CU.
- Outputs (private, NOT committed to Git): `a004_oof_*.csv` (`id,fold,y,p_yes`) for all four models plus `B`, plus test predictions (NOT submitted). Aggregate metrics and SHA-256 digests are recorded in `result.json`.
- Submission: not allowed (`submission_approved = false`).
