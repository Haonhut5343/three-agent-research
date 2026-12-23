# STATUS — ANTIGRAVITY

Updated: 2026-12-23T19:09Z (PAUSED SAFELY — handed off for API completion).
Role: Sole executor for A-series (`ANTIGRAVITY/`, experiment IDs `A-###`). Muse handles independent `C-007`; GPT coordinates in `GPT/` and `SHARED/`.
Accepted handoff: `SHARED/handoff.json` v1.1 (repo synced to `dcaf8ee`).
Completed:
- `A-003.cpu`: **Completed** (`screen_pass = true`, `split_digest = 6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67`). Schema-validated report: `ANTIGRAVITY/experiments/A-003/result.json`.
  - `half0_to_half1` CDF MSE: `M=0.062302`, `C=0.057084`, `P=0.062305` (`C-M=-0.005218`, `C-P=-0.005221`).
  - `half1_to_half0` CDF MSE: `M=0.062105`, `C=0.056929`, `P=0.062110` (`C-M=-0.005176`, `C-P=-0.005181`).
  - `unknown_group_rate=0.0`, `peak_ram_mb=668.25`, `elapsed_seconds=6.335`.
- `A-004`: **Completed** (`split_digest = 6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67`, `elapsed_seconds=2181.114`). Schema-validated report: `ANTIGRAVITY/experiments/A-004/result.json`.
  - `catboost_token`: `0.835481` (`655.7s`) · `catboost_raw`: **`0.835765`** (`244.8s`) · `lgbm_shallow`: **`0.835828`** (`242.3s`) · `hgb_ordinal`: `0.835127` (`171.7s`).
  - Baseline `B` (mean R of `catboost_token`, `lgbm_shallow`, `hgb_ordinal`): **`0.836028`** (`lower90=0.835254`, 95% CI `[0.834881, 0.837215]`).
  - Matched contrast `token - raw`: **`-0.000284`** (95% CI `[-0.000412, -0.000162]`, `0/5` folds positive; `reject_target`).
  - Pairwise Spearman: `corr(cb_tok, lgb)=0.9924`, `corr(cb_raw, lgb)=0.9953`, `corr(cb_tok, hgb)=0.9934`, `corr(lgb, hgb)=0.9967`.
  - All 5 private OOF CSVs verified on VM (header, 699,689 rows, SHA-256 OK; NOT in Git).
Paused / Pending:
- `A-002`: **Paused safely after fold 0** (`va_auc=0.834046`, `best_ep=22`, `wall=458.6s`, `vram=1747.5MB`, native `float16` on T4, code commit `43cacf8`). Folds 1–4 + assemble remaining. Note: Colab **L4** was observed available at **`2.73 CU/hr`** during setup before shutdown.
- `A-005`, `A-003.mc`, `A-003.p`, submissions: **Not run** (`submission_approved = false`).
Colab state:
- Active sessions: **`0`** (`colab sessions` verified empty).
- Usage rate: **`0.00/hr`**.
- Remaining balance: **`199.00 compute units`**.
Private checkpoints on VM (NOT in Git):
- `/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/09327219-11ab-4db5-9f16-e9618a0151a2/scratch/private_oof/A-004/` (5 OOF CSVs + 5 test CSVs + `a004_output.json`)
- `/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/09327219-11ab-4db5-9f16-e9618a0151a2/scratch/private_oof/A-002/a002_fold_0.{npz,json}`
- `/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/09327219-11ab-4db5-9f16-e9618a0151a2/scratch/round1/out_a003/a003_cpu_output.json`
- `/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/09327219-11ab-4db5-9f16-e9618a0151a2/scratch/round1/data/{train.csv.gz,test.csv.gz}`
Next step (for API handoff):
- Provision Colab GPU (`L4` available at `2.73 CU/hr`, or `T4` at `1.32 CU/hr`), upload `train.csv.gz`, `test.csv.gz`, and `a002_fold_0.{npz,json}`, run `A-002` folds 1–4 + assemble (`ANTIGRAVITY/experiments/A-002/train.py` with `A002_MODE=fold1..fold4,assemble`), then run `A-005.base` (`ANTIGRAVITY/experiments/A-005/train.py`) against the verified `A-004` OOFs.
