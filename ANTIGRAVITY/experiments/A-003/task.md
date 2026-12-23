# A-003 — Conditional-rank representation (`years_since_promotion` given `floor(years_at_company)`)

- Stage `A-003.cpu` (eligible now, 0 Colab CU): X-only screening on Kaggle CPU using **outer training fold 0** (`fold != 0`, 559,751 rows) from the canonical split (`scikit-learn==1.6.1`, `StratifiedKFold(5, shuffle=True, random_state=42)`). Target `y` is never read during screening and no pilot AUC is computed.
- Unit checks enforced:
  - Tenths grid check on `x = years_since_promotion` before `round(10 * x)`.
  - Toy array `[1, 1, 3]` marginal mid-ranks at `1, 2, 3` equal `1/3, 2/3, 5/6`.
  - Zero overlap between cross-fit halves (`rng` seed `730 + 0`).
  - Finite values in `[0, 1]` and monotone non-decreasing `C` within each group.
  - Independent permutations of `group` in reference and query for placebo `P` (separate streams from `SeedSequence(930 + 0)`).
- Screen rule: Ordinary `<=` CDF MSE against `1[x <= t]` over query rows and shared reference thresholds spaced 0.1 years, with identical shrinkage `k=100` for `M`, `C`, and `P`. Pass requires `C < M` and `C < P` in **both** cross-fit directions.
- Also logs installed package versions on Kaggle (`torch`, `catboost`, `lightgbm`, `xgboost`, `sklearn`, `tabm`, `rtdl_num_embeddings`, `pytabkit`) for `A-002` dependency verification.
- Stages `A-003.mc` and `A-003.p` remain gated on `screen_pass`, `A-002`, and explicit owner Colab CU cap approval.
- Submission: not allowed (`submission_approved = false`).
