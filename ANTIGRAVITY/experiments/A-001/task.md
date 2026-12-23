# A-001: end-to-end system test (simple baseline to small model, Kaggle and Colab in parallel)

- Translated by Claude. Status: completed 2026-12-22.
- Hypothesis: a headless pipeline on Kaggle CLI (CPU, light work) and Google Colab CLI (GPU T4, heavy work) is stable, runs in parallel, collects results by itself, shuts down Colab without leaking CU, and leaves a clean trace on GitHub.
- Data: `playground-series-s6e12` (`train.csv` 699689 rows, `test.csv` 299867 rows, 27 features, target `attrition` Yes/No). The Colab track uses a stratified sample of 50000 rows (`seed=42`).
- Track 1 (Kaggle CPU, private, internet off): `train_kaggle.py`. Stage 1 `LogisticRegression` L2, stage 2 small `LightGBM` (100 trees, `num_leaves=15`, `max_depth=4`). Same split as P-001: `StratifiedKFold(5, shuffle=True, random_state=42)`.
- Track 2 (Colab T4, ephemeral): `train_colab.py`. Small PyTorch `MLP` (`input -> 32 -> 16 -> 1`), 5 folds with the same split call on the 50k sample.
- Limits: Kaggle CPU about 1-3 minutes. Colab T4 about 1-3 minutes, estimated `< 0.15 CU`, automatic `colab stop` through `trap`.
- Success criteria:
  1. Both tracks finish without errors or a browser, with overlapping run times.
  2. Complete JSON results with valid 5-fold ROC AUC (> 0.75), versions, environment and parameter counts.
  3. Colab shuts down cleanly (`0` active sessions, `0.00/hr`).
  4. No raw data in the repo, `submitted: false`.
- Approval: the owner asked for this test directly on 2026-12-22.
