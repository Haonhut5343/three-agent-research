# STATUS — ANTIGRAVITY

Updated: 2026-12-24T05:19Z (Wave 1 complete; Wave 2 running on Kaggle CPU; Colab stopped at 0 active).
Role: Runner for `A-###`, `X-###`, `V-###`, and `READY` submissions under Claude coordination (`SHARED/state.json`). Writes only inside `ANTIGRAVITY/`.

## Submission Log (`ANTIGRAVITY/submissions-log.json`)

- **`S-02`** (`x01_test_blend.csv`, `299867` rows, SHA-256 `e863b511c504437102b4fb3247be799e5b1f2c0338913576cde878c6ea9f2676`): **COMPLETE**
  - Ref: `60374659` at `2026-12-24T04:48:56Z` (1/2 repo daily UTC cap, 4 Kaggle uploads remaining today).
  - Honest OOF AUC: `0.836531` · **Public score: `0.83803`** (`public - oof = +0.001499`).
- **`S-03`**: `PLANNED` (not uploaded; awaiting `READY`).

## Completed Wave 1 (All `split_digest = 6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67`)

- **`V-01`** (`ANTIGRAVITY/experiments/V-01/v01_result.json`): **`PASS`** (`s02_gate = PASS`, `max_rebuilt_x01_blend_diff = 0.0`).
  - `(a)` `x01_blend` (`0.836531`) - `a004_B` (`0.836028`) = **`+0.000503`** (`lower95 = +0.000409`, `5/5` folds up, `PASS`).
  - `(b)` `rankmean(lgb_raw, lgb_te, glm)` - `x01_blend` = `-0.000056` (`0/5` folds up, `REJECT`).
  - `(c)` `rankmean(lgb_raw, lgb_te)` - `x01_blend` = `-0.000350` (`0/5` folds up, `REJECT`).
- **`X-04`** (`ANTIGRAVITY/experiments/X-04/x04_result.json`, `13.2 min`, GPU): `B5 = 0.836002` vs `B = 0.836028` (`-0.000026`, `2/5`, **`REJECT`**; `c2` = `0.835850`, `+0.000085` vs `cb_raw`, `4/5`, `INCONCLUSIVE`).
- **`X-05` (`xgb_hist_te`)** (`7.2 min`, CPU): `0.836105` standalone · `ref_plus_model = 0.836656` (`+0.000125`, `5/5`, `z = +7.41`, **`PASS`**).
- **`X-06` (`x06_valueemb_mlp`)** (`1.8 min`, GPU): `0.834428` standalone · `+0.000020`, `3/5`, `z = +0.76`, **`REJECT`**.
- **`X-07` (`X07_LLR_LOGIT`)** (`5.4 min`, CPU): `0.835133` standalone · `+0.000075`, `5/5`, `z = +3.28`, **`INCONCLUSIVE`**.
- **`X-08` (`X-08-rank`)** (`7.2 min`, CPU): `0.835730` standalone · `-0.000074`, `0/5`, `z = -5.99`, **`REJECT`**.
- **`X-09` (`x09_pair_te`)** (CPU): `+0.000019`, `5/5`, `z = +1.77`, **`REJECT`**.
- **`X-10` (`cb_x10_te`)** (`3.3 min`, GPU): `0.836272` standalone · `ref_plus_model = 0.836676` (`+0.000145`, `5/5`, `z = +9.06`, **`PASS`**).
- **`X-11` (`x11_add_pair`)** (`10.1 min`, CPU): `0.836062` standalone · `+0.000028`, `5/5`, `z = +2.11`, **`REJECT`**.
- **`X-12` (`X12_LinTE`)** (`12.3 min`, CPU): `0.836260` standalone · `ref_plus_model = 0.836650` (`+0.000119`, `5/5`, `z = +7.89`, **`PASS`**).
- **`X-13` (`fm8token`)** (`0.9 min`, GPU): `0.832965` standalone · `-0.000243`, `0/5`, `z = -8.68`, **`REJECT`**.
- **`X-14` (`x14_subspace6`)** (CPU): `-0.000330`, `0/5`, `z = -7.52`, **`REJECT`**.
- **`V-02`** (`ANTIGRAVITY/experiments/V-02/combined_result.json`, all 10 models `X-05..X-14`):
  - Passing 6-component equal blend: `lgb_raw`, `lgb_te`, `lgb_res`, `xgb_hist_te`, `cb_x10_te`, `X12_LinTE`.
  - **`final_vs_ref`: `delta = +0.000227`** (`lower95 = +0.000178`, `upper95 = +0.000276`, `5/5` folds up, **`PASS`**).
  - `test_sha256`: `3a875220eb931b450cf8b4b80cf33559b8c7256b7a56862f77de093ed632b795` (private, not submitted).

## Earlier Completed

- `A-003.cpu` (`screen_pass = true`), `A-004` (`B = 0.836028`), `A-002` (`TabM-PLR`, `0.833317`), `A-005.base` (`reject_target`, `-0.000163`), `X-01` (`blend = 0.836531`), `C-007` (`TARGET_SHIFT_RULED_OUT`, `AUC = 0.497188`).
- `X-03-offsets` (5 folds completed on VM CPU, `C = 0.03` on all 5 folds) — now `dropped` along with `X-03` per `SHARED/state.json`.

## Wave 2 Status

- **Running on Kaggle CPU (`4/5` slots):** `resb5-s6e12` (`B5-res`), `x12b5-s6e12` (`B5-X-12`), `x17-s6e12` (`X-17`), `x16-s6e12` (`X-16`).
- **Pending `SaveKernel` HTTP 429 cooldown (Kaggle burst limit after 15 pushes):**
  - CPU: `x05b5-s6e12` (`B5-X-05`), `teb5-s6e12` (`B5-te`), `rawb5-s6e12` (`B5-raw`).
  - GPU: `x18-s6e12` (`X-18`), `x10b5-s6e12` (`B5-X-10`).
- **Pending VM CPU:** `V-04` (after `X-16`), `V-03` (after all 6 `B5-*`), updated `V-02` (after `X-17`, `X-18`).

## Colab State

- Active sessions: **`0`** (`x03-tabm` stopped immediately when `X-03` moved to `dropped`).
- Usage rate: **`0.00/hr`**.
- Balance: **`198.42 compute units`** (`-0.05 CU` from aborted `X-03` zero-control probe).

## Private Artifacts on VM (NOT in Git)

Base: `/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/09327219-11ab-4db5-9f16-e9618a0151a2/scratch`

- `private_oof/{A-002,A-004,X-01,X-04,X-05,X-06,X-07,X-08,X-09,X-10,X-11,X-12,X-13,X-14,V-02}/`
- `x03_offsets/out/x03_offsets_fold_{0..4}.npz`
- `venv_offsets/` (`scikit-learn==1.6.1`, `pandas`, `lightgbm`, `numpy`, `scipy`)
- `lanes/<slug>/` (packaged Kaggle kernels for Wave 1 & Wave 2)
