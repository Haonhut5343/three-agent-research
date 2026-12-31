# STATUS — ANTIGRAVITY

Updated: 2026-12-24T10:28Z (Queue complete: X-25..X-28, B5-X-22..28, V-10 PASS at 0.836966, V-11 REJECT at 0.836981).
Role: Runner for `A-###`, `X-###`, `B5-*`, `V-###`, and `READY` submissions under Claude coordination (`SHARED/state.json`). Writes only inside `ANTIGRAVITY/`.

## Submission Log (`ANTIGRAVITY/submissions-log.json`)

- **`S-02`** (`x01_test_blend.csv`, `299867` rows, SHA-256 `e863b511c504437102b4fb3247be799e5b1f2c0338913576cde878c6ea9f2676`): **COMPLETE**
  - Ref: `60374659` at `2026-12-24T04:48:56Z`.
  - Honest OOF AUC: `0.836531` · **Public score: `0.83803`** (`public - oof = +0.001499`).
- **`S-03`** (`combined_test.csv` from `V-02` batch 3, `299867` rows, SHA-256 `175c87c270628f2dc2c441eed6a5403fa43d2cd6f149af5b1f7e954789162063`): **COMPLETE**
  - Ref: `60380765` at `2026-12-24T07:17:59Z` (2/2 repo daily UTC cap; 3 Kaggle uploads remaining today).
  - Honest OOF AUC: `0.836802` · **Public score: `0.83827`** (`public - oof = +0.001468`, `+0.00024` public vs `S-02` matching `+0.000271` OOF).

## Blend & Validation Summary (All `split_digest = 6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67`)

- **`V-10`** (`ANTIGRAVITY/experiments/V-10/v10_result.json`, 13 `B5` equal blend: 7 original `B5` + `B5-X-23..28`, excluding `B5-X-22` vs 7 original `B5`): **`PASS`**
  - **`auc_a`: `0.836966`** (`lower90_one_sided_a = 0.836205`) · `auc_b` (7 `B5`): `0.836861`.
  - `a_minus_b`: **`delta = +0.000105`** (`lower95 = +0.000072`, `upper95 = +0.000139`, **`5/5`** folds up, **`PASS`** vs `0.0001` threshold, `spearman_a_b = 0.999727`).
  - Private `test_sha256`: `ed24bd91548477b897167b469c9ee49fb18c8b99ed1691d16d210e24a3c0443f` (next submission candidate `S-04` from `2026-12-25 00:00 UTC`).
- **`V-11`** (`ANTIGRAVITY/experiments/V-11/v11_result.json`, cross-fitted logistic stack over the 13 `V-10` members vs `V-10` `0.836966`): **`REJECT`**
  - `ridge` (primary): `0.836981` (`delta = +0.000015`, `lower95 = -0.000000`, `upper95 = +0.000030`, `5/5`, `REJECT`, `final_lambda = 1e-05`, `test_sha256 = e327be46bcc99403d13461f52cbf447222f2a09d2a2ec2219cfdc11277706d72`).
  - `nonneg`: `0.836982` (`delta = +0.000015`, `lower95 = -0.000000`, `upper95 = +0.000030`, `5/5`, `REJECT`, `final_lambda = 1e-05`, `test_sha256 = 6cbe9e50c40e29bbff382f66655ee2ecd1bccdb498dd499a2f6c7f19fd59b4e5`).
  - Top ridge weights (fold SD `0.0082..0.0340`): `x18_cat_from_glm_b5` `0.2496`, `x25_glmstart_12pairs_b5` `0.2146`, `X12_LinTE_b5` `0.1771`, `x28_mlp_from_start_b5` `0.1747`, `x23_glmstart_nocounts_b5` `0.1721`.
- **Gen-2 Bagged `B5` Models Completed (`B5-X-22..28`):**
  - `B5-X-22` (`x22_glmstart_counts_b5`, 62.7m CPU): `0.836822` standalone, `ref+m = 0.836741` (`+0.000210`, `5/5`, `z = +16.18`, `PASS`, `r = 0.9976`). Excluded from `V-10` per `SHARED/state.json`.
  - `B5-X-23` (`x23_glmstart_nocounts_b5`, 53.4m CPU): **`0.836829`** standalone (best single model), `ref+m = 0.836743` (`+0.000212`, `5/5`, `z = +16.35`, `PASS`, `r = 0.9976`).
  - `B5-X-24` (`x24_xgb_counts_b5`, ~60m CPU): `0.836655` standalone, `ref+m = 0.836704` (`+0.000173`, `5/5`, `PASS`, `r = 0.9975`).
  - `B5-X-25` (`x25_glmstart_12pairs_b5`, 79.4m CPU): `0.836802` standalone, `ref+m = 0.836753` (`+0.000222`, `5/5`, `z = +16.14`, `PASS`, `r = 0.9973`).
  - `B5-X-26` (`x26_cat_from_start_b5`, 31.4m GPU): `0.836591` standalone, `ref+m = 0.836745` (`+0.000214`, `5/5`, `z = +13.67`, `PASS`, `r = 0.9961`).
  - `B5-X-27` (`x27_linear_from_start_b5`, 79.4m CPU): `0.836704` standalone, `ref+m = 0.836754` (`+0.000223`, `5/5`, `z = +15.04`, `PASS`, `r = 0.9969`).
  - `B5-X-28` (`x28_mlp_from_start_b5`, 26.9m GPU): `0.836031` standalone, `ref+m = 0.836737` (`+0.000206`, `5/5`, `z = +10.26`, `PASS`, `r = 0.9941`).
- **Gen-2 Singles Completed (`X-25`, `X-26`, `X-27`, `X-28` — all PASS vs `REF`):**
  - `X-25` (`x25_glmstart_12pairs`, 14.6m CPU): **`0.836694`** standalone (`+0.000612` vs `lgb_te`, `PASS`), `ref_plus_model = 0.836740` (`+0.000209`, `5/5`, `z = +14.57`, **`PASS`**, `Spearman = 0.9970`).
  - `X-26` (`x26_cat_from_start`, 6.5m GPU): **`0.836502`** standalone (`+0.000420` vs `lgb_te`, `PASS`), `ref_plus_model = 0.836738` (`+0.000207`, `5/5`, `z = +12.85`, **`PASS`**, `Spearman = 0.9960`).
  - `X-27` (`x27_linear_from_start`, 15.2m CPU): **`0.836555`** standalone (`+0.000473` vs `lgb_te`, `PASS`), `ref_plus_model = 0.836735` (`+0.000204`, `5/5`, `z = +13.12`, **`PASS`**, `Spearman = 0.9966`).
  - `X-28` (`x28_mlp_from_start`, 5.9m GPU): `0.835931` standalone (`-0.000152` vs `lgb_te`, `REJECT`), `ref_plus_model = 0.836728` (`+0.000197`, `5/5`, `z = +9.59`, **`PASS`**, `Spearman = 0.9938`).
- **`V-09`** (`ANTIGRAVITY/experiments/V-09/v09_result.json`, 7 `B5` + `X-22` + `X-24` vs 7 `B5`):
  - **`auc_a`: `0.836916`** (`lower90 = 0.836154`) · `auc_b` (7 `B5`): `0.836861`.
  - `a_minus_b`: `delta = +0.000055` (`lower95 = +0.000037`, `upper95 = +0.000073`, `5/5` folds up, `REJECT` vs `0.0001` threshold, `spearman_a_b = 0.999921`).
  - `X-22` (`x22_glmstart_counts`, 11.8m CPU): **`0.836665`** standalone (`+0.000582` vs `lgb_te`, `PASS`), `+0.000185` vs `REF` (`5/5`, `z = +13.59`, **`PASS`**).
  - `X-23` (`x23_glmstart_nocounts`, 10.3m CPU): **`0.836715`** standalone (`+0.000632` vs `lgb_te`, `PASS`), `+0.000195` vs `REF` (`5/5`, `z = +14.44`, **`PASS`** — beats `X-22` by `+0.000050`, so value counts slightly hurt).
  - `X-24` (`x24_xgb_counts`, 13.2m CPU): **`0.836417`** standalone (`+0.000335` vs `lgb_te`, `PASS`), `+0.000151` vs `REF` (`5/5`, `z = +10.14`, **`PASS`**).
- **`V-08`** (`ANTIGRAVITY/experiments/V-08/v08_result.json`, 7 `B5` + `X-21` vs 7 `B5`):
  - `auc_a`: `0.836850` (`lower90 = 0.836088`) · `auc_b` (7 `B5`): **`0.836861`**.
  - `a_minus_b`: `delta = -0.000011` (`lower95 = -0.000023`, `upper95 = +0.000001`, `1/5` folds up, **`REJECT`**, `spearman_a_b = 0.999967`).
  - `X-21` (`x21_multi_te`, 8.0m CPU): `0.836203` standalone (`+0.000121` vs `lgb_te`, `4/5`, `PASS`), `+0.000040` vs `REF` (`4/5`, `REJECT`).
- **`V-07`** (`ANTIGRAVITY/experiments/V-07/v07_result.json`, 7 `B5` + `X-19` + `X-20` vs 7 `B5`):
  - `auc_a`: `0.836855` (`lower90 = 0.836093`) · `auc_b` (7 `B5`): **`0.836861`**.
  - `a_minus_b`: `delta = -0.000006` (`lower95 = -0.000021`, `upper95 = +0.000008`, `1/5` folds up, **`REJECT`**, `spearman_a_b = 0.999954`).
  - `X-19` (`x19_lgb_student`, 12.8m CPU): `0.836349` standalone (`+0.000266` vs `lgb_te`, `PASS`), `+0.000039` vs `REF` (`REJECT`).
  - `X-20` (`x20_cat_student`, 4.3m GPU): `0.836424` standalone (`+0.000342` vs `lgb_te`, `PASS`), `+0.000137` vs `REF` (`PASS`).
- **`V-01`** (`ANTIGRAVITY/experiments/V-01/v01_result.json`): **`PASS`** (`s02_gate = PASS`).
  - `(a)` `x01_blend` (`0.836531`) - `a004_B` (`0.836028`) = **`+0.000503`** (`5/5`, **`PASS`**).
  - `(b)` `rankmean(raw, te, glm)` - `x01_blend` = `-0.000056` (`0/5`, `REJECT`).
  - `(c)` `rankmean(raw, te)` - `x01_blend` = `-0.000350` (`0/5`, `REJECT`).
- **`V-02`** (`ANTIGRAVITY/experiments/V-02/combined_result.json`, `X-05..X-14`, `X-17`, `X-18`; excluding `X-16`):
  - Passing 7-component equal blend: `lgb_raw`, `lgb_te`, `lgb_res`, `xgb_hist_te`, `cb_x10_te`, `X12_LinTE`, `x18_cat_from_glm` (**OOF `0.836802`**).
  - `final_vs_ref`: **`+0.000271`** (`lower95 = +0.000223`, `upper95 = +0.000320`, `5/5`, **`PASS`**).
  - Private `test_sha256`: `175c87c270628f2dc2c441eed6a5403fa43d2cd6f149af5b1f7e954789162063`.
- **`V-04`** (`ANTIGRAVITY/experiments/V-04/v04_result.json`): `(raw, te, X-16)` (`0.836461`) - `(raw, te, lgb_res)` (`0.836531`) = `-0.000070` (`0/5`, **`REJECT`**).
- **`V-06`** (`ANTIGRAVITY/experiments/V-06/v06_result.json`, 17 single-run models, cross-fitted logistic stack vs 7-member `V-02` `0.836802`):
  - `ridge` (primary): `0.836867` (`delta = +0.000064`, `lower95 = +0.000037`, `upper95 = +0.000091`, `5/5`, **`REJECT`** vs `0.0001` threshold; keep equal weights per `SHARED/state.json`).
  - `nonneg`: `0.836826` (`delta = +0.000024`, `lower95 = -0.000002`, `upper95 = +0.000050`, `4/5`, **`REJECT`**).
- **`V-03`** (`ANTIGRAVITY/experiments/V-03/v03_result.json`, 7 bagged `B5` vs 7 single `V-02`):
  - **`auc_a` (7 bagged `B5`): `0.836861`** (`lower90_one_sided_a = 0.836099`, passes Path B target `>= 0.8366` and `> 0.8355`).
  - `auc_b` (7 single `V-02`): `0.836802`.
  - `a_minus_b`: `delta = +0.000059` (`lower95 = +0.000023`, `upper95 = +0.000095`, `5/5`, **`REJECT`** vs `0.0001` threshold).
  - Private `test_sha256`: `baf9d0ea50a44dc9b17ade582d96eb60099d135fe59c8fc0e9656cafd7fd86b5`.

## Single-Run Models Completed (`ANTIGRAVITY/experiments/<ID>/`)

| ID | Model | Time | Standalone OOF | vs REF (`+25%`) | z | Verdict |
|---|---|---:|---:|---:|---:|---|
| `X-04` | `B5` trees vs `A-004 B` | 13.2m | `0.836002` | `-0.000026` (vs `B`) | - | `REJECT` |
| `X-05` | `xgb_hist_te` | 7.2m | `0.836105` | `+0.000125` (`5/5`) | `+7.41` | **`PASS`** |
| `X-06` | `x06_valueemb_mlp` | 1.8m | `0.834428` | `+0.000020` (`3/5`) | `+0.76` | `REJECT` |
| `X-07` | `X07_LLR_LOGIT` | 5.4m | `0.835133` | `+0.000075` (`5/5`) | `+3.28` | `INCONCLUSIVE` |
| `X-08` | `X-08-rank` | 7.2m | `0.835730` | `-0.000074` (`0/5`) | `-5.99` | `REJECT` |
| `X-09` | `x09_pair_te` | - | - | `+0.000019` (`5/5`) | `+1.77` | `REJECT` |
| `X-10` | `cb_x10_te` | 3.3m | `0.836272` | `+0.000145` (`5/5`) | `+9.06` | **`PASS`** |
| `X-11` | `x11_add_pair` | 10.1m | `0.836062` | `+0.000028` (`5/5`) | `+2.11` | `REJECT` |
| `X-12` | `X12_LinTE` | 12.3m | `0.836260` | `+0.000119` (`5/5`) | `+7.89` | **`PASS`** |
| `X-13` | `fm8token` | 0.9m | `0.832965` | `-0.000243` (`0/5`) | `-8.68` | `REJECT` |
| `X-14` | `x14_subspace6` | - | - | `-0.000330` (`0/5`) | `-7.52` | `REJECT` |
| `X-16` | `x16_res_lowc` (`C=0.01`) | 14.8m | `0.835993` | `-0.000008` (`3/5`) | - | `REJECT` |
| `X-17` | `x17_te_from_glm` | - | - | `+0.000061` (`5/5`) | `+4.11` | `REJECT` |
| `X-18` | `x18_cat_from_glm` | 10.5m | `0.836078` | `+0.000102` (`5/5`) | `+6.34` | **`PASS`** |

## Bagged `B5` Models Completed (All 7/7)

| ID | Model | Time | Single OOF | Bagged OOF | Gain |
|---|---|---:|---:|---:|---:|
| `B5-raw` | `lgb_raw_b5` | 24.2m | `0.835823` | `0.835971` | `+0.000148` |
| `B5-te` | `lgb_te_b5` | 35.7m | `0.836082` | `0.836350` | `+0.000267` |
| `B5-res` | `lgb_res_b5` | 56.7m | `0.835841` | `0.836040` | `+0.000199` |
| `B5-X-05` | `xgb_hist_te_b5` | 36.8m | `0.836105` | `0.836366` | `+0.000261` |
| `B5-X-10` | `cb_x10_te_b5` | 14.9m | `0.836272` | `0.836452` | `+0.000180` |
| `B5-X-12` | `X12_LinTE_b5` | 64.2m | `0.836260` | **`0.836515`** | `+0.000255` |
| `B5-X-18` | `x18_cat_from_glm_b5` | 51.0m | `0.836078` | `0.836261` | `+0.000183` |

## Dropped / Earlier Completed

- Dropped (per `SHARED/state.json`): `X-03`, `X-03-offsets`, `B5-X-16`, `B5-X-17`, `X-02`, `A-003.mc`, `S-01`.
- Earlier completed: `A-003.cpu` (`screen_pass = true`), `A-004` (`B = 0.836028`), `A-002` (`TabM-PLR`, `0.833317`), `A-005.base` (`reject_target`), `X-01` (`blend = 0.836531`), `C-007` (`TARGET_SHIFT_RULED_OUT`, `AUC = 0.497188`).

## Resource State

- **Colab:** **`0` active sessions**, usage rate **`0.00/hr`**, balance **`198.31 compute units`** (`-0.16 CU` settled from aborted `X-03` probe after `X-03` moved to `dropped`; earlier `198.42` before billing settled).
- **Kaggle:** `0` running batch kernels from this queue.

## Private Artifacts on VM (NOT in Git)

Base: `/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/09327219-11ab-4db5-9f16-e9618a0151a2/scratch`

- `private_oof/{A-002,A-004,X-01,X-04..X-14,X-16..X-28,B5-raw,B5-te,B5-res,B5-X-05,B5-X-10,B5-X-12,B5-X-18,B5-X-22..B5-X-28,V-02,V-03,V-04,V-06,V-07,V-08,V-09,V-10,V-11}/`
- `x03_offsets/out/x03_offsets_fold_{0..4}.npz`
- `venv_offsets/` (`scikit-learn==1.6.1`, `pandas`, `lightgbm`, `numpy`, `scipy`)

- X-63 | fold 0 | AUC 0.837257 | 63.0 min | NVIDIA L4 | 183.07 CU left
- X-63 | fold 1 | AUC 0.837754 | 62.8 min | NVIDIA L4 | 180.57 CU left
- X-63 | fold 2 | AUC 0.836443 | 62.8 min | NVIDIA L4 | 177.61 CU left
- X-63 | fold 3 | AUC 0.837870 | 62.8 min | NVIDIA L4 | 174.88 CU left
- X-63 | fold 4 | AUC 0.837097 | 62.1 min | NVIDIA L4 | 172.14 CU left
- X-65 | fold 0 | AUC 0.836912 | 75.6 min | NVIDIA L4 | 168.50 CU left
- X-65 | fold 1 | AUC 0.837533 | 75.6 min | NVIDIA L4 | 165.10 CU left
- X-65 | paused after fold 1 | stopped per Claude (X-71 priority); folds 0-1 + log saved locally | 164.87 CU left
- X-71 | waiting for GPU | HTTP 503 on A100, L4, G4 (07:15Z-07:52Z); H100 rejected; 0 active sessions | 164.87 CU left
- X-71 | waiting for GPU | diagnostic: T4 allocates instantly (stopped right away), only A100/L4/G4 return HTTP 503 (capacity) | 164.87 CU left
- X-71 | fold 4 speed (part 1) | 145 rows/s (step 200 of 18720 loss 2.2650; step 9360 loss 1.7685) | est ~5.4 h/fold @ 1.32 CU/hr (~7.1 CU/fold) | Tesla T4 | 164.41 CU left
- X-71 | fold 4 speed (part 2) | 178 rows/s (step 200 of 43730 loss 0.9096) | est 2800000/178 = 15730 s (4.37 h part 2, ~5.0 h total/fold, ~6.6 CU/fold on T4 @ 1.32 CU/hr) | Tesla T4 | 164.08 CU left
- X-71 | folds 0, 1, 2, 3 | on Kaggle (Claude), do not run them on Colab | after fold 4 go on with X-72, see SHARED/state.json
- X-71 | fold 4 | AUC 0.836570 | 324.6 min | Tesla T4 | 157.70 CU left
- X-72 | folds 3, 4 | on Kaggle (Claude), Colab trains only folds 0, 1, 2 | X-73 (seed 3003) is ready, start it in a second Colab session now if allowed
- X-72 | fold 0 | AUC 0.836938 | 357.6 min | Tesla T4 | 149.79 CU left
- U-65 | small job for Antigravity, no GPU | upload folds 0 and 1 of X-65 as private data set mytivi268/s6e12-x65-folds, steps in SHARED/state.json
- U-65 | dropped, not needed any more | X-72 folds 1, 2 on Colab are the most important job, then X-73
- X-72, X-73 | new way of working | no watching loop, start EXEC/colab_folds.py on the Colab machine and end the turn, steps in SHARED/state.json
- ALL | Claude took over the Colab and training work, 27 Dec 12:24 ICT, decision of the owner | Antigravity: no jobs, do not start X-72 or X-73
- A-006 | ready for Antigravity, 27 Dec 15:19 ICT, decision of the owner | start EXEC/colab_run.py on one Colab machine, steps in SHARED/state.json. This replaces the line above
- A-006 | failed (driver bug) | Tesla T4 (v6e1 timeout 240s, A100 HTTP 503, L4 interrupted at 10m) | 0 rows/s (driver exited on line 15) | 143.56 CU left (session stopped, 0 active)
  driver.log: only for Colab
  diag: /content=True, /kaggle=True, /kaggle/input=True (contents=[]). colab-run.py line 15 checks `os.path.isdir("/kaggle/input")`, which is True (empty dir) on Colab, so the driver exits immediately before entering its loop. Also note: VM uses KAGGLE_API_TOKEN env var (no ~/.kaggle/kaggle.json); passed safely via /root/.kaggle/access_token (chmod 600) and driver env.
- A-006 | ready again, 27 Dec 16:00 ICT | driver repaired, torch script on GPUs. New: keep the session alive with a watcher, steps in SHARED/state.json
- A-006 | start (2002.1) | Tesla T4, 15360 MiB (mytivi268/gpt2-torch; L4 HTTP 503) | 143 rows/s (step 200 of 18720 loss 2.2920) | 143.54 CU left
- A-006 | UPLOADED s6e12-gpt2-s2002-fold1 | AUC 0.837255 | 358 min | Tesla T4 | 135.62 CU left
- A-006 | note from Claude, 28 Dec 02:58 ICT | after fold 2 of seed 2002 is UPLOADED: stop driver and trainer, start the new driver version once (step 4), see the note of A-006 in SHARED/state.json
- A-006 | ready again, 28 Dec 08:30 ICT, note from Claude | X-72 complete, no active Colab session. Look at 'colab sessions' first, an active one belongs to the owner's notebook: then change nothing. Else start the newest driver, see the note in SHARED/state.json
- A-006 | start (x361-code:1001.0) | Tesla T4, 15360 MiB (mytivi268/gpt2-torch; L4 HTTP 503) | 213 rows/s (step 200 of 18720 loss 3.1565) | 126.24 CU left
- A-006 | PAUSED, 28 Dec 17:03 ICT, note from Claude | the owner ends the T4 session and runs a bigger card himself. No new session, no watcher, until he writes again
- A-006 | READY, 28 Dec 17:06 ICT, note from Claude | the pause above is cancelled: Antigravity runs Colab. New steps in SHARED/state.json: end the T4 session, start an A100 (else L4), newest driver, keep it alive
- A-006 | start v13 (x365-code:1001.0) | Tesla T4, 15360 MiB (A100 HTTP 503, L4 HTTP 503) | folds side by side: 1 | 32 rows/s (step 200 of 18720 loss 3.0414) | GPU 95%, 2277/15360 MiB | 124.87 CU left | 1.40 CU/hr (1.32 T4 + 0.08 pre-existing CPU)
- A-006 | UPLOADED s6e12-x365-code-s1001-fold0 | AUC 0.835519 | 105 min | Tesla T4 | 122.64 CU left
- A-006 | NOW, 28 Dec 19:12 ICT, note from Claude | kill only the trainer of x365-code:5005.0 on the T4, the driver takes x431-code:5005.0 by itself. Details: last step of A-006 in SHARED/state.json
- A-006 | UPLOADED s6e12-x366-code-s1001-fold0 | AUC 0.836247 | 87 min | Tesla T4 | 119.74 CU left
- A-006 | UPLOADED s6e12-x431-code-s5005-fold0 | AUC 0.836918 | 221 min | Tesla T4 | 114.71 CU left
- A-006 | READY, 29 Dec 05:25 ICT, note from Claude | the Colab session died after fold 0 of seed 5005 (0 active sessions at 05:17). Start again when you have machine time and no session is active, see the note in SHARED/state.json
- A-006 | start 29 Dec (x366-code:7007.0) | Tesla T4, 15360 MiB (A100 HTTP 503, L4 HTTP 503; TPU b006 V6E1/V5E1 both timeout 240s, skipped) | folds side by side: 1 | 24 rows/s (step 200 of 18720 loss 3.1040) | GPU 97%, 2303/15360 MiB | 110.49 CU left | 1.32 CU/hr
- A-006 | UPLOADED s6e12-x366-code-s7007-fold0 | AUC 0.835962 | 83 min | Tesla T4 | 108.84 CU left
- A-006 | UPLOADED s6e12-x366-code-s7007-fold1 | AUC 0.836281 | 81 min | Tesla T4 | 106.99 CU left
- A-006 | UPLOADED s6e12-x366-code-s7007-fold2 | AUC 0.835120 | 83 min | Tesla T4 | 105.06 CU left
- A-006 | UPLOADED s6e12-x366-code-s7007-fold3 | AUC 0.836391 | 89 min | Tesla T4 | 103.03 CU left
- A-006 | UPLOADED s6e12-x366-code-s7007-fold4 | AUC 0.835565 | 90 min | Tesla T4 | 101.09 CU left
- A-006 | READY, 30 Dec 06:10 ICT, note from Claude | x431-code:5005.1 was UPLOADED at 03:18 (AUC 0.837219, 245 min), then the session died (0 active sessions at 06:08). Start again when you have machine time and no session is active, see the note in SHARED/state.json
- A-006 | start 30 Dec (x470-code:5005.2) | Tesla T4, 15360 MiB (A100 HTTP 503, L4 HTTP 503) | folds side by side: 1 | 23 rows/s (step 200 of 18720 loss 2.3214) | GPU 97%, 2591/15360 MiB | 94.29 CU left | 1.32 CU/hr
- A-006 | checkpoint 14:00 UTC | state of x470-code-s5005-fold2 saved on Kaggle (part 1 done 208 rows/s, part 2 running) | Tesla T4, 99%, 5215/15360 MiB | 93.41 CU left
- A-006 | hunt 15:39 UTC | A100 (--high-mem 3m timeout), L4 (3m timeout) -> T4 Standard (1.32 CU/hr) | 91.73 CU left

- A-006 | night shift ack 17:07 UTC (31 Dec 00:07 ICT) | read ANTIGRAVITY/NIGHT.md, watching a006 (Tesla T4 Standard, x470-code:5005.2 running, 1.32 CU/hr) and HANDOVER/LIVE.md until ~07:30 ICT | 89.86 CU left

- A-006 | UPLOADED s6e12-x470-code-s5005-fold2 | AUC 0.835879 (base 0.836224, ft 0.835879; ready.json bool TypeError, fold ok) | 148 min | Tesla T4 | 88.43 CU left

- A-006 | hunt 18:18 UTC | A100 std (90s timeout), A100 --high-mem (90s timeout), L4 (180s timeout) -> T4 Standard (1.32 CU/hr) | 88.43 CU left

- A-006 | takeover 19:15 UTC (31 Dec 02:15 ICT) | HANDOVER/LIVE.md stayed at 00:56 ICT (>60 min in two looks: 01:59 & 02:15 ICT); set SHARED/coordinator.json to G per NIGHT.md; a006 T4 running x470-code:14014.9 | 87.18 CU left

- A-006 | heartbeat 21:16 UTC (31 Dec 04:16 ICT) | coordinator G active (LIVE.md still 00:56 ICT); a006 Tesla T4 running x470-code:14014.9 (99% GPU, 5215/15360 MiB, last ckpt 21:07 UTC) | 84.54 CU left

- A-006 | UPLOADED s6e12-x470-code-s14014-fold9 | AUC 0.0 (all-rows 699689, x470_gpt2_full) | 270 min | Tesla T4 | 82.45 CU left | upload-ready.yml run 52855875391 success

- A-006 | hunt 22:58 UTC | A100 std (90s timeout), A100 --high-mem (90s timeout), L4 (180s timeout) -> T4 Standard (1.32 CU/hr) | 82.45 CU left

- A-006 | machine time ends | 00:27 UTC (31 Dec 07:27 ICT) | leaving a006 Tesla T4 running x470-code:4004.9 (step 13665/54660, 262 rows/s, last ckpt 00:25 UTC, 99% GPU); coordinator G active (LIVE.md still 00:56 ICT); upload-ready.yml run 52855875391 succeeded | 80.55 CU left

- A-006 | start 31 Dec 03:35 UTC (x470-code:4004.9, resumed step 19999/54660) | Tesla T4, 15360 MiB (parallel A100/L4 refused: precondition failed; TPU V6E1 timeout 15s) | folds side by side: 1 | 98 rows/s (step 20199/54660 loss 0.8842, warmup) | GPU 99%, 5071/15360 MiB | 79.94 CU left | 1.32 CU/hr

- A-006 | heartbeat 05:19 UTC (31 Dec 12:19 ICT) | a006 Tesla T4 running x470-code:4004.9 (step 40995/54660, 257 rows/s, loss 0.8764, last ckpt 05:18 UTC, ~50 min left); colab-run v27 queued x446-code:16016.0 & x444-code:8008.0 next | 77.85 CU left

- A-006 | UPLOADED s6e12-x470-code-s4004-fold9 | AUC 0.0 (all-rows 699689, x470_gpt2_full; READY x470_3orders_own & x470_3orders_public) | 157 min (resumed) | Tesla T4 | 76.64 CU left

- A-006 | hunt 06:22 UTC | A100 std (90s timeout), A100 --high-mem (90s timeout), L4 (180s timeout) -> T4 Standard (1.32 CU/hr); driver started for x446-code:16016.0 | 76.53 CU left

- A-006 | UPLOADED s6e12-x446-code-s16016-fold0 | AUC 0.829104 (Pythia-70m; WEAKER THAN THE STACK: own -6.2e-05, public -6.1e-05, dropped) | 67 min | Tesla T4 | 75.27 CU left

- A-006 | hunt 07:36 UTC | A100 std (90s timeout), A100 --high-mem (90s timeout), L4 (180s timeout) -> T4 Standard (1.32 CU/hr); driver started for x444-code:8008.0 (DistilGPT2) | 75.05 CU left

- A-006 | UPLOADED s6e12-x444-code-s8008-fold0 | AUC 0.836981 (DistilGPT2; READY x444_1orders_own +2.9e-05 & x444_1orders_public +1.5e-05) | 115 min | Tesla T4 | 71.68 CU left (next job x470-code:11011.9 already running part 2)

- A-006 | heartbeat 13:26 UTC (31 Dec 20:26 ICT) | a006 Tesla T4 running x470-code:11011.9 (step 40995/54660 at 12:45 UTC, 263 rows/s, last ckpt 13:20 UTC, ~15-20 min left); x444-1orders-own packed #1 in 1_NEN_NOP | 67.39 CU left

- A-006 | UPLOADED s6e12-x470-code-s11011-fold9 | AUC 0.0 (all-rows 699689, x470_gpt2_full; READY x470_4orders_own & x470_4orders_public, share 0.25) | 259 min | Tesla T4 | 66.95 CU left

- A-006 | hunt 13:58 UTC | A100 std (90s timeout), A100 --high-mem (90s timeout), L4 (180s timeout) -> T4 Standard (1.32 CU/hr); driver started for x444-code:8008.1 (DistilGPT2 fold 1) | 66.84 CU left

- A-006 | handoff to remote 14:36 UTC (31 Dec 21:36 ICT) | local watcher stopped; leaving active Colab session `a006` (`gpu-t4-s-usc1b1-317qtt498nvho`, Tesla T4 Standard, 1.32 CU/hr, `66.04 CU` left) running `x444-code:8008.1` (DistilGPT2 fold 1, part 2 running, est finish ~15:55 UTC / 22:55 ICT, driver `colab-run` v28). Kaggle/Pipeline: all Kaggle jobs (`X-610`, `X-611`, `X-461` TPU, `X-612`) are `da_train`; Pipeline packed today's outputs `X-470-4orders-own` (`S-44` READY), `X-470-4orders-public`, `x444-1orders-own` (`S-43` READY, fold 0 AUC `0.836981`, `+2.9e-05` own / `+1.5e-05` public), `x444-1orders-public`; `x446` Pythia-70m dropped (`0.829104`). Submissions: `5` slots left for UTC day `2026-12-31` on `mytivi268` (run `inventory` first); priority Top-5 before 17:00 UTC (24:00 ICT) / final cutoff 05:00 ICT 01 Jan: `X-602-auc-all-mean` (OOF `0.837909`), `X-605-mean-public` (OOF `0.837904`, 5/5 up), `X-470-4orders-own` (`S-44`), `X-470-4orders-public`, and `x444` DistilGPT2 (2-fold after `8008.1` or `S-43` fallback). Full inventory & GPT audit notes in `ANTIGRAVITY/HANDOVER_FOR_GPT.md`. Coordinator remains `G` (`SHARED/coordinator.json`).

- A-006 | hunt 15:10 UTC (remote takeover restart) | A100 std (90s timeout), A100 --high-mem (90s timeout), L4 (180s timeout) -> T4 Standard (1.32 CU/hr); driver restarted to resume x444-code:8008.1 | 65.59 CU left

- A-006 | UPLOADED s6e12-x444-code-s8008-fold1 | AUC 0.837282 (DistilGPT2 fold 1 PASS: own +1.8e-05, public +6e-06; 2-fold avg own +2.35e-05) | 120 min | Tesla T4 | 62.96 CU left

- A-006 | hunt 17:20 UTC | A100 std (90s timeout), A100 --high-mem (90s timeout), L4 (180s timeout) -> T4 Standard (1.32 CU/hr); starting x470-code:12012.9 | 62.96 CU left

- A-006 | heartbeat 19:22 UTC (1 Jan 02:22 ICT) | coordinator G active; a006 Tesla T4 running x470-code:12012.9 (99% GPU, 5217/15360 MiB, 281 rows/s, last ckpt 19:07 UTC) | 60.33 CU left

- A-006 | UPLOADED s6e12-x470-code-s12012-fold9 | AUC 0.0 (all-rows 699689, x470_gpt2_full; READY x470_5orders_own & x470_5orders_public, share 0.25) | 242 min | Tesla T4 | 57.69 CU left

- A-006 | FINAL WRAP-UP 21:28 UTC (1 Jan 04:28 ICT) | Submitted all 5/5 final slots for UTC day 2026-12-31: S-46 X-FINAL-SUPER-01 = 0.83901 (NEW #1 ALL-TIME RECORD!), S-47 X-470-5orders-own = 0.83898, S-48 X-470-5orders-public = 0.83897, S-49 X-444-2fold-own = 0.83897, S-45 X-602-auc-all-mean = 0.83893; 0 slots left; stopped Colab session a006 cleanly (0 active) | 57.58 CU left
