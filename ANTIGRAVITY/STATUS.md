# STATUS — ANTIGRAVITY

Updated: 2026-12-23T06:18Z (PAUSED SAFELY).
Role: Sole executor (`ANTIGRAVITY/`, experiment IDs `A-###`). Muse is paused; GPT coordinates in `GPT/` and `SHARED/`.
Accepted handoff: `SHARED/handoff.json` v1.0 at commit `1ac2fec`.
Current state (PAUSED):
- `A-003.cpu`: **Completed** (`screen_pass = true`, `split_digest = 6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67`). Report validated against `SHARED/result.schema.json` in `ANTIGRAVITY/experiments/A-003/result.json`.
  - `half0_to_half1` CDF MSE: `M=0.062302`, `C=0.057084`, `P=0.062305` (`C-M=-0.005218`, `C-P=-0.005221`).
  - `half1_to_half0` CDF MSE: `M=0.062105`, `C=0.056929`, `P=0.062110` (`C-M=-0.005176`, `C-P=-0.005181`).
  - `unknown_group_rate=0.0`, `peak_ram_mb=668.25`, `elapsed_seconds=6.335`.
- `A-004`: **Running asynchronously on Kaggle** (`mytivi268/a004-s6e12-tree-baseline`, not polled during pause; download outputs on resume).
- `A-002`: **Paused safely after fold 0** (`va_auc=0.834046`, `best_ep=22`, `wall=458.6s`, `vram=1747.5MB`, native `float16` on T4, code commit `43cacf8`). Fold 1 stopped early at ep 11 per owner pause request.
  - Saved private checkpoints on VM (NOT in Git): `/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/09327219-11ab-4db5-9f16-e9618a0151a2/scratch/private_oof/A-002/a002_fold_0.npz` and `a002_fold_0.json`.
- `A-005`, `A-003.mc`, `A-003.p`, submissions: **Not run** (`submission_approved = false`).
Colab state:
- Active sessions: **`0`** (`colab sessions` verified empty).
- Usage rate: **`0.00/hr`**.
- Remaining balance: **`199.00 compute units`** (total spent so far ≈ `0.29 CU` from `199.29`).
Other private files on VM (NOT in Git):
- `/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/09327219-11ab-4db5-9f16-e9618a0151a2/scratch/round1/out_a003/a003_cpu_output.json`
- `/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/09327219-11ab-4db5-9f16-e9618a0151a2/scratch/round1/data/{train.csv.gz,test.csv.gz}`
Next step on resume (1 action):
- Download `A-004` outputs from Kaggle (`mytivi268/a004-s6e12-tree-baseline`), upload saved `a002_fold_0.{npz,json}` + compressed data to a fresh Colab session, run `A-002` folds 1–4 + assemble, then run `A-005.base`.
