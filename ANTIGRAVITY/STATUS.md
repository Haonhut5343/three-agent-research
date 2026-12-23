# STATUS — ANTIGRAVITY

Updated: 2026-12-23T20:08Z (TONIGHT queue completed; 0 active Colab sessions).
Role: Executor for A-series (`ANTIGRAVITY/`, experiment IDs `A-###`) and runner of reviewed Kaggle/Colab jobs (`X-01`, `C-007`) under Claude coordination for tonight (`SHARED/TONIGHT.md`).
Handoff note: `M-001` (`migrate-en`) was cancelled and removed locally per owner instruction (handed back to Claude). Antigravity wrote only inside `ANTIGRAVITY/`.

## Completed Jobs (All Verified `split_digest = 6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67`)

- **`A-003.cpu`** (`ANTIGRAVITY/experiments/A-003/result.json`, schema-validated): **Completed** (`screen_pass = true`).
  - `half0_to_half1` CDF MSE: `M=0.062302`, `C=0.057084`, `P=0.062305` (`C-M=-0.005218`, `C-P=-0.005221`).
  - `half1_to_half0` CDF MSE: `M=0.062105`, `C=0.056929`, `P=0.062110` (`C-M=-0.005176`, `C-P=-0.005181`).
  - `unknown_group_rate=0.0`, `peak_ram_mb=668.25`, `elapsed_seconds=6.335`.

- **`A-004`** (`ANTIGRAVITY/experiments/A-004/result.json`, schema-validated): **Completed** (`elapsed_seconds=2181.114`, Kaggle GPU T4 x2).
  - `catboost_token`: `0.835481` (`655.7s`) · `catboost_raw`: **`0.835765`** (`244.8s`) · `lgbm_shallow`: **`0.835828`** (`242.3s`) · `hgb_ordinal`: `0.835127` (`171.7s`).
  - Baseline `B` (mean rank of `catboost_token`, `lgbm_shallow`, `hgb_ordinal`): **`0.836028`** (`lower90=0.835254`, 95% CI `[0.834881, 0.837215]`).
  - Matched contrast `token - raw`: **`-0.000284`** (95% CI `[-0.000412, -0.000162]`, `0/5` folds positive; `reject_target`).

- **`A-002`** (`ANTIGRAVITY/experiments/A-002/result.json`, schema-validated): **Completed** (`TabM-PLR`, `908,320` params, Colab T4 `torch.float16`, code commit `43cacf8`).
  - Pooled OOF AUC: **`0.833317`** (mean fold AUC: `0.833601`).
  - Fold AUCs: `[0.834046, 0.833935, 0.832917, 0.834116, 0.832994]` · Best epochs: `[22, 7, 18, 12, 11]`.
  - Per-fold wall sec: `[458.6, 227.0, 407.9, 304.0, 287.1]` (sum `1684.5s`, assemble `6.6s`) · Peak VRAM: `1747.1-1747.5 MB`.
  - `oof_sha256`: `d05958b1216532ceac7d5173f91dda83bd1d68f76194187287f156ed415db4ce` (`699,689` rows).
  - `test_sha256`: `8244246969a9ff2826bf43c053ba6e0e79d6b873f3b5e56bf20a0a3669cdb180` (`299,867` rows).

- **`A-005.base`** (`ANTIGRAVITY/experiments/A-005/result.json`, schema-validated): **Completed** (local VM CPU, `0` CU, `elapsed_seconds=243.069`, exact O(N) weighted-group AUC matching `scipy.stats.rankdata` with `max_abs_err=0.0` on first 5 replicates, same RNG seed `2031`).
  - `auc_B`: **`0.836028`** · `auc_N_standalone`: `0.833317` (`-0.002711` vs `B`) · `portfolio_auc` `E(N) = (3*B + R(N))/4`: **`0.835865`**.
  - `paired_delta` (`E(N) - B`): **`-0.000163`** (mean fold delta `-0.000146`, 95% CI `[-0.000208, -0.000114]`, `0/5` folds positive).
  - Verdict: **`reject_target`** · `lower90=0.835090` · `path_b_portfolio_pass = false`.
  - Spearman with `N`: `B_vs_N=0.9903`, `cb_tok=0.9884`, `lgb=0.9883`, `hgb=0.9885`.

- **`X-01`** (`ANTIGRAVITY/experiments/X-01/x01_result.json` + `x01-s6e12-cpu.log`, script's own JSON format): **Completed** (Kaggle CPU `mytivi268/x01-s6e12-cpu`, private, internet off, `26.0 min`, `0` CU).
  - Sanity check: `lgb_raw = 0.835823` vs `A-004 lgbm_shallow = 0.835828` (diff `-0.000004`, well within `0.0003` tolerance).
  - Standalone OOF AUC: `lgb_raw = 0.835823` · `glm = 0.835372` · `lgb_te = 0.836082` · `lgb_res = 0.835841` · `blend = 0.836531`.
  - Contrasts:
    - `lgb_res - lgb_raw` (primary): `+0.000018` (95% CI `[-0.000170, +0.000206]`, `3/5` folds up) → **`INCONCLUSIVE`**.
    - `lgb_te - lgb_raw`: **`+0.000259`** (95% CI `[+0.000145, +0.000373]`, `5/5` folds up) → **`PASS`**.
    - `glm - lgb_raw`: `-0.000452` (95% CI `[-0.000660, -0.000244]`, `0/5` folds up) → **`REJECT`**.
    - `blend - lgb_raw`: **`+0.000708`** (95% CI `[+0.000622, +0.000794]`, `5/5` folds up) → **`PASS`**.
    - `blend - lgb_res`: **`+0.000690`** (95% CI `[+0.000576, +0.000804]`, `5/5` folds up) → **`PASS`**.
  - `X-03` gate (`lgb_res-lgb_raw` or `glm-lgb_raw` passes): **NOT MET** (neither passed).

- **`C-007`** (`ANTIGRAVITY/experiments/C-007/c007_result.json` + `c007-s6e12-shift-cpu.log`, script's own JSON format): **Completed** (Kaggle CPU `mytivi268/c007-s6e12-shift-cpu`, private, internet off, `33.6s`, `0` CU).
  - Adversarial AUC: **`0.497188`** (95% CI `[0.492764, 0.501431]`, `permutation_p=0.886`, `null_mean=0.499952`, `null_p95=0.503712`, `duplicate_profile_share=0.0`).
  - Decision: **`TARGET_SHIFT_RULED_OUT`**.

## Not Run / Gated

- `A-003.mc`, `A-003.p`, `X-03`, and Kaggle submissions: **Not run** (`submitted = false`, `submission_approved = false`).
- `M-001` (`migrate-en`): **Cancelled** per owner instruction and handed back to Claude.

## Colab State

- Active sessions: **`0`** (`colab sessions` verified empty).
- Usage rate: **`0.00/hr`**.
- Balance history: `199.27 CU` (initial) → `199.00 CU` (after `A-002` fold 0, `-0.27 CU`) → `198.94 CU` (after aborted L4 setup, `-0.06 CU`) → **`198.47 CU`** (after `A-002` folds 1–4 + assemble + stop, `-0.47 CU` tonight; `0.74 CU` total `A-002` T4).

## Private Artifacts on VM (NOT in Git)

Base scratch directory: `/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/09327219-11ab-4db5-9f16-e9618a0151a2/scratch`

- `private_oof/A-004/` (5 OOF CSVs + 5 test CSVs + `a004_output.json` + log)
- `private_oof/A-002/` (`a002_fold_{0..4}.{npz,json}`, `a002_oof_tabm_plr.csv`, `a002_test_tabm_plr.csv`, `a002_output.json`)
- `private_oof/X-01/` (5 OOF CSVs + 5 test CSVs + `x01_result.json` + log)
- `round1/out_a003/a003_cpu_output.json`
- `round1/out_c007/{c007_result.json,c007-s6e12-shift-cpu.log}`
- `round1/a005_base_output.json`
- `round1/data/{train.csv.gz,test.csv.gz,test.csv}`
