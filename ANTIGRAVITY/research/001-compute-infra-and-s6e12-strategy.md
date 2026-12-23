---
id: A-R001
author: Antigravity, translated and merged with proposed-scope by Claude
date: 2026-12-22
status: active for infrastructure, historical for assignments
summary: Verified headless Kaggle and Colab setup on Antigravity's VM, and a first plan to add neural diversity to P-001.
later_changes: Both CLIs are authenticated since A-001. Colab is a shared pool (D-017, D-019). Muse is retired (D-016).
---

# Headless parallel infrastructure and strategy after P-001

## Verified infrastructure, 2026-12-22

- Coordinating VM: 4 CPU, 15 GB RAM, about 85 GB free disk, **no GPU**. Suitable for code, smoke tests, analysis and OOF blending. Not for heavy training on about 700k rows.
- Outbound access checked and working: `pypi.org`, `www.kaggle.com`, `colab.research.google.com`, `colaboratory.googleapis.com/mcp`.
- **Kaggle CLI 2.2.6** (`/home/antigravity/.local/bin/kaggle`): `kaggle kernels push`, `status`, `output`. Authentication by `KAGGLE_API_TOKEN` (local format check `KGAT_<32 hex chars>` in `kaggle_api_extended.py`).
- **google-colab-cli 0.8.1** (`/home/antigravity/.local/bin/colab`, Apache-2.0, Google): runtimes on CPU or GPU (`T4`, `L4`, `A100`, `H100`, `--high-mem`), `colab run` / `colab exec`, `colab download`, `colab usage`, `colab stop`.
- `--auth oauth2` uses a remote copy-paste flow (`REMOTE_REDIRECT_URI = "https://sdk.cloud.google.com/applicationdefaultauthcode.html"`, `token_usage="remote"`). It needs no localhost server or browser on the VM. Partial consent is handled (`flow.oauth2session.scope = None`).
- `keyrings.alt` is installed with `~/.config/python_keyring/keyringrc.cfg` (`PlaintextKeyring`, mode `600`), so the OAuth2 token persists on headless Linux.

## Evidence from Muse and the history

- C-001 confirmed train 699689 x 29, test 299867 x 28, 27 features, 0 missing, 17.7918% positive.
- Q0: no ID or row-order signal (`id_auc = 0.499416`, `label_autocorr_lag1 = 0.001061`), no unusual near duplicates (`nn_ratio_test_over_train = 0.9956`). CatBoost seed curve on fold 0: 1 seed 0.835614, 2 seeds 0.835695, 4 seeds 0.835750 (about +0.000136).
- P-001, 1 seed per family: `catboost_token` 0.835537, `lgbm_shallow` 0.835932, `hgb_onehot` 0.835112, rank blend 0.836372, about 0.00023 below the path B mark 0.8366.
- History, Phase 2C-2G: GBDT saturates early at the margin. Neural models (`TabM-PLR`, `RealMLP-DCN`, `FT-TokTF`) added more (+8.3e-6 in Phase 2G, GBDT -0.7e-6). Whole-Number Steps, Digit-IntCat and nested HAL-TE were the core features.

## Conclusions

- Kaggle lane: quick checks, new features, sparse linear or GAM baselines, shallow GBDT, data validation.
- Colab lane: neural tabular models, several seeds on L4/A100 or T4 when cheaper, a checkpoint per fold, `colab stop` right after completion.
- Run both lanes in parallel with asynchronous `kaggle kernels push`.
- Keep `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` so that OOF files can be joined. Prefer families and representations that P-001 lacks (neural models, `XGBoost`, sparse linear/GAM, step and digit features) over repeating it.

## Uncertain at the time

- Current Top 5% threshold and whether V8 artifacts still exist.
- Real time and CU per fold of TabM-PLR or RealMLP on the Colab image (Python 3.13 + CUDA 13), and compatibility of `pytabkit` and `rtdl_num_embeddings`.
- Performance per cost of L4 versus T4 on about 700k tabular rows.

## Proposed next experiments

1. `A-001a`, Kaggle: Whole-Number Steps / Digit-IntCat + nested HAL-TE (strict in-fold) with `XGBoost` or sparse one-hot `LogisticRegression`. Measure the paired difference against P-001.
2. `A-001b`, Colab: one-fold benchmark of speed, VRAM and CU between T4 and L4 with `Residual MLP + PLR` or `TabM-PLR`. If worthwhile, run 5 folds and test the marginal gain in a rank blend.

The ID A-001 was later used for the system test. `A-001a` was never run under this ID. `A-001b` became A-002.
