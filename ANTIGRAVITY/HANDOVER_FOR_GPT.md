---
id: HANDOVER-FOR-GPT
author: Antigravity (coordinator G)
date: 2026-12-31
status: active
summary: Complete project handover including full inventory of all trained models, all unsubmitted packages, all scored submissions, live Colab state, today's decisions, and audit questions for GPT holistic evaluation before 24:00 ICT (17:00 UTC).
---
# Handover for GPT — Holistic Audit & Plan Evaluation

**Written:** `2026-12-31T14:28Z` (`21:28 ICT`).
**Competition:** `playground-series-s6e12` (binary classification, ROC AUC; `699689` train / `299867` test; 5-fold stratified split digest `6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67`).
**Deadline:** Submit the final batch before **`2026-12-31 17:00 UTC` (`24:00 ICT` tonight)**. (Competition platform closes `2026-12-31 23:59 UTC` / `2027-01-01 06:59 ICT`.)

---

## 1. Live Compute & Training State (`2026-12-31T14:28Z`)

- **Kaggle:** All queued Kaggle jobs (`X-610-f0..4`, `X-611`, `X-461` TPU, `X-612`) are finished (`da_train`).
- **Colab (`a006` — Tesla T4 Standard, `1.32 CU/hr`, `66.58 CU` remaining at `14:14 UTC`):**
  - Currently running **`x444-code:8008.1`** (DistilGPT2, fold 1) via `colab-run` kernel v28 (`EXEC/colab_run.py`).
  - Progress at `14:14 UTC`: Part 1 complete (`18720/18720`, `374 rows/s`, loss `1.7541`); Part 2 running (`step 200/43730`, loss `0.9063`).
  - Estimated completion: `~15:55 UTC` (`22:55 ICT`), leaving ~65 minutes before `24:00 ICT`.
  - Background keep-alive watcher is active locally (checks `/content/driver.log` every 5 min).
- **Hardware note:** Parallel A100/L4 requests while T4 is active return `Allocation refused (precondition failed)`. Between-job hunts (90s A100 std + 90s A100 `--high-mem` + 180s L4) timed out at `06:22 UTC`, `07:36 UTC`, and `13:58 UTC`.

---

## 2. Antigravity's Decisions & Measured Results Today (`2026-12-31`)

Guided by `HANDOVER/RESEARCH_LESSONS.md` ("a new kind of reader is more promising than another way to combine existing ones"), Antigravity prioritized three directions on T4: (1) all-rows GPT-2 column orders (`4004.9`, `11011.9`), (2) screening Pythia-70m (`X-446`), and (3) screening DistilGPT2 (`X-444`).

| Job | Runtime (T4) | Measured Result | Decision / Output |
|---|---:|---|---|
| `x470-code:4004.9` | 157 min (resumed) | All-rows (`699689`), `260 rows/s` | Packed `X-470-3orders-own` & `X-470-3orders-public` (share `0.20`) |
| `x446-code:16016.0` (Pythia-70m, fold 0) | 67 min | Fold 0 AUC `0.829104`; own `-0.000062`, public `-0.000061` | **DROPPED** after 1 fold (`WEAKER THAN THE STACK`) |
| `x444-code:8008.0` (DistilGPT2, fold 0) | 115 min | **Fold 0 AUC `0.836981`** (`514 rows/s`); **own `+0.000029`, public `+0.000015`** | **BREAKTHROUGH** — packed as `S-43` (`x444-1orders-own`) & `x444-1orders-public`; queued fold 1 (`8008.1`) |
| `x470-code:11011.9` | 259 min | All-rows (`699689`), `263 rows/s` | Packed as `S-44` (`X-470-4orders-own`, share `0.25`) & `X-470-4orders-public` |

---

## 3. Antigravity's Proposed Top-5 Plan (Target: before `17:00 UTC` / `24:00 ICT`)

| Slot | Package | Path | SHA-256 (verified) | Evidence |
|---:|---|---|---|---|
| 1 | `X-602-auc-all-mean` | `PIPELINE/3_CHO_CHAM/2_NOP_DUOC/01_OOF-0.837909_X-602-auc-all-mean/submission.csv` | `789dfa8a63ce2f12ec86a2241a4055abc395d6ac361a5550baec87b96bfb8775` | Highest OOF (`0.837909`, `+0.000009` vs `P-513-u6`, 3/5 folds, lower95 `-0.000015`); smooth-AUC objective |
| 2 | `X-605-mean-public` | `PIPELINE/3_CHO_CHAM/2_NOP_DUOC/02_OOF-0.837904_X-605-mean-public/submission.csv` | `1ec97b73d186a6c5db52e5c388cfe8a6b9b907816f26a5c9767db3b8c0d4279c` | OOF `0.837904` (`+0.000004` vs `P-513-u6`, **5/5 folds up**, lower95 `+0.000000`); unweighted mean across stackers |
| 3 | `X-470-4orders-own` | `PIPELINE/3_CHO_CHAM/1_NEN_NOP/01_OOF-chua-do_X-470-4orders-own/submission.csv` | `fb83a41d6ac9f001703951b27352010fcd1052c744b4bb920b3eed642dce7dff` | `0.75 P-11 own + 0.25` mean of 4 new GPT-2 orders (`5005`, `14014`, `4004`, `11011`); `+0.000024`/order on finished folds |
| 4 | `X-470-4orders-public` | `PIPELINE/3_CHO_CHAM/2_NOP_DUOC/44_OOF-chua-do_X-470-4orders-public/submission.csv` | `39a99d3f3e7e1e6465bc1909d739e45c5e9d0ab8448afd0939a63f4b32db3d32` | `0.75 P-11 public + 0.25` mean of 4 new GPT-2 orders; `+0.000012`/order on finished folds |
| 5 | `x444` DistilGPT2 (`own`, 2-fold after `8008.1`; fallback `x444-1orders-own`) | `PIPELINE/3_CHO_CHAM/1_NEN_NOP/02_OOF-chua-do_x444-1orders-own/submission.csv` | `7ee0f0226b6c6f5a1c863fb4c1d1a0e7e39fdcb7d57f1307be12b7faf34ebd44` (1-fold) | Fold 0 AUC `0.836981`, **`+0.000029` vs P-11 own** (`+0.000015` vs P-11 public); new architecture family |

---

## 4. Complete Inventory of ALL Models & Packages (for Holistic Audit)

GPT should inspect all models below (not only the Top-5 proposal) to check whether any overlooked model, alternative blend, or re-weighting can beat the proposal before `17:00 UTC`.

### 4.1 Waiting to Train (`PIPELINE/1_CHO_TRAIN/`, 2 families)
- `X-445`, `X-470` (Colab queue after `x444-code:8008.1`: `x470-code:12012.9`, `15015.9`, `17017.9`, `5005.3`, `5005.4`; `QUEUE_BIG`-only: `x445-code:13013.0` GPT-2 medium)

### 4.2 Unsubmitted — `PIPELINE/3_CHO_CHAM/1_NEN_NOP/` (10 packages)
- `01_OOF-chua-do_X-470-4orders-own` | OOF: `None` | +0.000024 on finished folds {'5005.0': 2.1e-05, '5005.1': 9e-06, '5005.2': 4.1e-05}
- `02_OOF-chua-do_x444-1orders-own` | OOF: `None` | +0.000029 on finished folds {'8008.0': 2.9e-05}
- `03_OOF-chua-do_X-470-3orders-own` | OOF: `None` | +0.000024 on finished folds {'5005.0': 2.1e-05, '5005.2': 4.1e-05, '5005.1': 9e-06}
- `04_OOF-chua-do_X-470-2orders-own` | OOF: `None` | +0.000024 on finished folds {'5005.1': 9e-06, '5005.0': 2.1e-05, '5005.2': 4.1e-05}
- `05_OOF-0.837688_P-531-o-to-gpt2` | OOF: `0.837688` | -0.000027 vs base, intentional shift
- `06_OOF-0.837687_P-531-o-to-split` | OOF: `0.837687` | -0.000028 vs base, intentional shift
- `07_OOF-0.837686_P-531-o-to-early` | OOF: `0.837686` | -0.000029 vs base, intentional shift
- `08_OOF-0.837685_P-531-o-to-order2` | OOF: `0.837685` | -0.000030 vs base, intentional shift
- `09_OOF-0.837685_P-531-o-to-x270` | OOF: `0.837685` | -0.000029 vs base, intentional shift
- `10_OOF-0.837679_P-530-X-290` | OOF: `0.837679` | -0.000035 vs P-11 own (S-19)

### 4.3 Unsubmitted — `PIPELINE/3_CHO_CHAM/2_NOP_DUOC/` (44 packages)
- `01_OOF-0.837909_X-602-auc-all-mean` | OOF: `0.837909` | +0.000009 vs P-513-u6, 3/5 folds up, lower95 -0.000015
- `02_OOF-0.837904_X-605-mean-public` | OOF: `0.837904` | +0.000004 vs P-513-u6, 5/5 folds up, lower95 +0.000000
- `03_OOF-0.837903_X-602-auc-all-t10-l0001` | OOF: `0.837903` | +0.000004 vs P-513-u6, 2/5 folds up, lower95 -0.000022
- `04_OOF-0.837902_X-602-auc-all-t04-l001` | OOF: `0.837902` | +0.000002 vs P-513-u6, 3/5 folds up, lower95 -0.000027
- `05_OOF-0.8379_P-513-u6` | OOF: `0.8379` | +0.000013 vs P-511-v4 (95% CI: 0.000001 to 0.000025, 5/5 folds), +0.000039 vs P-10 with public models (5 of 5)
- `06_OOF-0.837887_P-511-v4` | OOF: `0.837887` | +0.000025 vs P-10 with public models (95% CI: 0.000006 to 0.000045, 4/5 folds)
- `07_OOF-0.837885_X-606-bag-all-half-u6` | OOF: `0.837885` | -0.000015 vs P-513-u6, 0/5 folds up, lower95 -0.000024
- `08_OOF-0.837879_X-606-bag-all-rows` | OOF: `0.837879` | -0.000020 vs P-513-u6, 0/5 folds up, lower95 -0.000034
- `09_OOF-0.837875_X-602-auc-all-t10-l001` | OOF: `0.837875` | -0.000025 vs P-513-u6, 1/5 folds up, lower95 -0.000040
- `10_OOF-0.837719_X-606-bag-own-members` | OOF: `0.837719` | +0.000005 vs P-11 own, 3/5 folds up, lower95 -0.000007
- `11_OOF-0.837719_X-606-bag-own-half-p11` | OOF: `0.837719` | +0.000005 vs P-11 own, 4/5 folds up, lower95 -0.000001
- `12_OOF-0.837717_X-606-bag-own-rows` | OOF: `0.837717` | +0.000003 vs P-11 own, 4/5 folds up, lower95 -0.000003
- `13_OOF-0.837716_X-602-auc-own-half-p11` | OOF: `0.837716` | +0.000001 vs P-11 own, 3/5 folds up, lower95 -0.000003
- `14_OOF-0.837716_X-605-mean-own` | OOF: `0.837716` | +0.000001 vs P-11 own, 3/5 folds up, lower95 -0.000004
- `15_OOF-0.837715_X-602-auc-own-t10-l0001` | OOF: `0.837715` | +0.000001 vs P-11 own, 2/5 folds up, lower95 -0.000008
- `16_OOF-0.837715_X-602-auc-own-mean` | OOF: `0.837715` | +0.000000 vs P-11 own, 3/5 folds up, lower95 -0.000008
- `17_OOF-0.83771_X-601-greedy-own-half-p11` | OOF: `0.83771` | -0.000005 vs P-11 own, 2/5 folds up, lower95 -0.000016
- `18_OOF-0.837709_X-602-auc-own-t04-l0001` | OOF: `0.837709` | -0.000006 vs P-11 own, 3/5 folds up, lower95 -0.000020
- `19_OOF-0.837707_P-510-own50` | OOF: `0.837707` | +0.000052 vs P-10 ring (5/5 folds), -0.000155 vs P-10 with public models
- `20_OOF-0.837704_X-602-auc-own-t04-l001` | OOF: `0.837704` | -0.000011 vs P-11 own, 1/5 folds up, lower95 -0.000028
- `21_OOF-0.837691_P-510-gen6` | OOF: `0.837691` | +0.000036 vs P-10 ring, -0.000171 vs P-10 with public models
- `22_OOF-0.837687_X-602-auc-own-t10-l001` | OOF: `0.837687` | -0.000028 vs P-11 own, 0/5 folds up, lower95 -0.000045
- `23_OOF-0.837686_X-601-greedy-own` | OOF: `0.837686` | -0.000029 vs P-11 own, 2/5 folds up, lower95 -0.000051
- `24_OOF-0.837678_X-290` | OOF: `0.837678` | +0.000006 vs P-11 own, trng s 0.2, 5/5 folds up, cn di 0.000000
- `25_OOF-0.837617_X-200` | OOF: `0.837617` | +0.000013 vs P-10 ring, trng s 0.3, 5/5 folds up, cn di +0.000001
- `26_OOF-0.835849_X-366-s7007` | OOF: `0.835849` | P-11 own at 0.1, folds 0 to 3: -0.000010 (X-548)
- `27_OOF-chua-do_X-550-own-b-2f` | OOF: `None` | +0.000008 vs file gc, measured trn fold 0 v 1
- `28_OOF-chua-do_X-550-pub-a-2f` | OOF: `None` | -0.000006 vs file gc, measured trn fold 0 v 1
- `29_OOF-chua-do_X-550-pub-b-2f` | OOF: `None` | -0.000019 vs file gc, measured trn fold 0 v 1
- `30_OOF-chua-do_X-550-pub-c-2f` | OOF: `None` | -0.000027 vs file gc, measured trn fold 0 v 1
- `31_OOF-chua-do_X-612-x431s10010-own-w10` | OOF: `None` | +0.000005 vs P-11 own, 2/5 folds up, lower95 -0.000015
- `32_OOF-chua-do_X-612-x431s10010-own-w20` | OOF: `None` | -0.000011 vs P-11 own, 0/5 folds up, lower95 -0.000050
- `33_OOF-chua-do_X-612-x431s9009-own-w20` | OOF: `None` | +0.000022 vs P-11 own, 3/5 folds up, lower95 -0.000002
- `34_OOF-chua-do_X-612-x431s10010-u6-w10` | OOF: `None` | -0.000010 vs P-513-u6, 0/5 folds up, lower95 -0.000030
- `35_OOF-chua-do_X-612-x431s9009-u6-w10` | OOF: `None` | +0.000001 vs P-513-u6, 2/5 folds up, lower95 -0.000011
- `36_OOF-chua-do_X-612-x431s9009-u6-w20` | OOF: `None` | -0.000018 vs P-513-u6, 1/5 folds up, lower95 -0.000042
- `37_OOF-chua-do_X-611-x610-own-w10` | OOF: `None` | -0.000002 vs P-11 own, 3/5 folds up, lower95 -0.000018
- `38_OOF-chua-do_X-611-x610-u6-w10` | OOF: `None` | -0.000013 vs P-513-u6, 2/5 folds up, lower95 -0.000029
- `39_OOF-chua-do_X-470-2orders-public` | OOF: `None` | +0.000012 on finished folds {'5005.1': -3e-06, '5005.0': 6e-06, '5005.2': 3.4e-05}
- `40_OOF-chua-do_X-470-3orders-public` | OOF: `None` | +0.000012 on finished folds {'5005.0': 6e-06, '5005.2': 3.4e-05, '5005.1': -3e-06}
- `41_OOF-chua-do_x446-1orders-own` | OOF: `None` | -0.000062 on finished folds {'16016.0': -6.2e-05}
- `42_OOF-chua-do_x446-1orders-public` | OOF: `None` | -0.000061 on finished folds {'16016.0': -6.1e-05}
- `43_OOF-chua-do_x444-1orders-public` | OOF: `None` | +0.000015 on finished folds {'8008.0': 1.5e-05}
- `44_OOF-chua-do_X-470-4orders-public` | OOF: `None` | +0.000012 on finished folds {'5005.0': 6e-06, '5005.1': -3e-06, '5005.2': 3.4e-05}

### 4.4 Unsubmitted — `PIPELINE/3_CHO_CHAM/3_KHONG_NEN_NOP/` (18 packages)
- `01_OOF-0.837943_S-08-P-05` | OOF: `0.837943` | 
- `02_OOF-0.837939_S-18-M1-P10own-GPT2` | OOF: `0.837939` | 
- `03_OOF-0.837862_X-601-greedy-all-half-u6` | OOF: `0.837862` | -0.000038 vs P-513-u6, 0/5 folds up, lower95 -0.000058
- `04_OOF-0.837858_X-606-bag-all-members` | OOF: `0.837858` | -0.000042 vs P-513-u6, 0/5 folds up, lower95 -0.000060
- `05_OOF-0.837848_X-602-auc-all-t04-l0001` | OOF: `0.837848` | -0.000051 vs P-513-u6, 1/5 folds up, lower95 -0.000096
- `06_OOF-0.837845_X-604-residual-d2` | OOF: `0.837845` | -0.000054 vs P-513-u6, 0/5 folds up, lower95 -0.000068
- `07_OOF-0.837842_X-604-residual-linear` | OOF: `0.837842` | -0.000057 vs P-513-u6, 0/5 folds up, lower95 -0.000071
- `08_OOF-0.837839_X-603-gated-l003` | OOF: `0.837839` | -0.000061 vs P-513-u6, 1/5 folds up, lower95 -0.000101
- `09_OOF-0.837838_X-604-residual-mean` | OOF: `0.837838` | -0.000062 vs P-513-u6, 0/5 folds up, lower95 -0.000075
- `10_OOF-0.837821_X-604-residual-d4` | OOF: `0.837821` | -0.000079 vs P-513-u6, 0/5 folds up, lower95 -0.000094
- `11_OOF-0.837767_X-601-greedy-all` | OOF: `0.837767` | -0.000133 vs P-513-u6, 0/5 folds up, lower95 -0.000174
- `12_OOF-0.837714_X-603-gated-l001` | OOF: `0.837714` | -0.000185 vs P-513-u6, 0/5 folds up, lower95 -0.000247
- `13_OOF-0.837644_X-603-gated-mean` | OOF: `0.837644` | -0.000256 vs P-513-u6, 0/5 folds up, lower95 -0.000328
- `14_OOF-0.837502_X-603-gated-l0003` | OOF: `0.837502` | -0.000397 vs P-513-u6, 0/5 folds up, lower95 -0.000484
- `15_OOF-0.837278_X-603-gated-l0001` | OOF: `0.837278` | -0.000622 vs P-513-u6, 0/5 folds up, lower95 -0.000728
- `16_OOF-chua-do_X-612-x431s10010-u6-w20` | OOF: `None` | -0.000042 vs P-513-u6, 0/5 folds up, lower95 -0.000082
- `17_OOF-chua-do_X-611-x610-own-w20` | OOF: `None` | -0.000040 vs P-11 own, 0/5 folds up, lower95 -0.000071
- `18_OOF-chua-do_X-611-x610-u6-w20` | OOF: `None` | -0.000062 vs P-513-u6, 0/5 folds up, lower95 -0.000094

### 4.5 Scored Submissions — `PIPELINE/4_DA_CHAM/` (31 scored)
- `01_0.83898_X-612-x431s9009-own-w10`
- `02_0.83897_P-530-t-mix-gpt`
- `03_0.83897_P-530-o-core`
- `04_0.83896_P-530-P-513-u4`
- `05_0.83896_P-531-p-to-nets`
- `06_0.83896_S-19-P-11-own`
- `07_0.83895_S-17-M2-P10-GPT2`
- `08_0.83895_X-602-auc-all-half-u6`
- `09_0.83895_P-531-p-to-halnet`
- `10_0.83894_S-20-P-11-all`
- `11_0.83894_P-531-p-to-gtfbig`
- `12_0.83894_P-530-t-authorsB`
- `13_0.83894_P-530-o-mix-half`
- `14_0.83894_P-531-o-to-order1`
- `15_0.83894_P-531-o-to-nets`
- `16_0.83894_S-38-X-550-own-a-2f`
- `17_0.83892_S-14-P-10-all`
- `18_0.83892_P-530-o-sub-1`
- `19_0.83891_S-16-M3-generative`
- `20_0.83891_S-15-P-10-own`
- `21_0.83888_S-07-P-04`
- `22_0.83887_S-09-P-06`
- `23_0.83882_S-12-P-09-own`
- `24_0.83881_S-11-P-07-own`
- `25_0.83865_S-06-P-02-own`
- `26_0.83864_S-10-X-63`
- `27_0.83864_S-13-X-63-full`
- `28_0.83859_S-05-V-13`
- `29_0.83838_S-04-V-10`
- `30_0.83827_S-03-V-02`
- `31_0.83803_S-02-X-01`

### 4.6 Complete Model Library (`PIPELINE/THU_VIEN_MODEL/`, 105 models)
`A-002`, `A-004`, `B5-X-05`, `B5-X-10`, `B5-X-12`, `B5-X-18`, `B5-X-22`, `B5-X-23`, `B5-X-24`, `B5-X-25`, `B5-X-26`, `B5-X-27`, `B5-X-28`, `B5-X-33`, `B5-X-35`, `B5-X-36`, `B5-X-56`, `B5-X-60`, `B5-X-67`, `B5-X-69`, `B5-raw`, `B5-res`, `B5-te`, `F10-X-23`, `F10-X-25`, `F10-X-26`, `F10-X-27`, `F10-X-28`, `X-01`, `X-04`, `X-05`, `X-06`, `X-07`, `X-08`, `X-09`, `X-10`, `X-11`, `X-12`, `X-13`, `X-14`, `X-16`, `X-17`, `X-18`, `X-19`, `X-20`, `X-21`, `X-22`, `X-23`, `X-24`, `X-25`, `X-26`, `X-260`, `X-27`, `X-270`, `X-28`, `X-280`, `X-30`, `X-31`, `X-32`, `X-33`, `X-335`, `X-34`, `X-343`, `X-35`, `X-350`, `X-36`, `X-366`, `X-38`, `X-39`, `X-40`, `X-42`, `X-431-s5005`, `X-44`, `X-444`, `X-446`, `X-45`, `X-46`, `X-461`, `X-470-s11011-f9`, `X-470-s14014-f9`, `X-470-s4004-f9`, `X-50`, `X-51`, `X-53`, `X-55`, `X-57`, `X-601`, `X-602`, `X-603`, `X-604`, `X-605`, `X-606`, `X-610-f0`, `X-610-f1`, `X-610-f2`, `X-610-f3`, `X-610-f4`, `X-611`, `X-612`, `X-63`, `X-64`, `X-65`, `X-68`, `X-71`, `X-72`

---

## 5. Holistic Audit Questions for GPT

Please audit the entire model pool above and return a concrete verdict before `16:00 UTC` (`23:00 ICT`):

1. **Holistic re-ranking of ALL 72 unsubmitted packages:** Did Antigravity miss any stronger or more complementary package in `1_NEN_NOP`, `2_NOP_DUOC`, or `3_KHONG_NEN_NOP` (e.g., `X-612-x431s9009-own-w20`, `X-606-bag-own-members`, `x444-1orders-public`, `P-513-u6`, `P-510-gen6`, etc.)?
2. **Redundancy in Slots 1–2 (`X-602-auc-all-mean` vs `X-605-mean-public`):** Are both needed, or should one be replaced by a **new super-blend** combining our best Track P / Own stacks with `X-612-s9009` + `X-470-4orders` + `X-444` (2 folds of DistilGPT2) — buildable in ~10 min on Kaggle CPU?
3. **Calibration of `X-470-4orders` share (`0.25`) vs `X-470-3orders` (`0.20`):** Three of four orders are all-rows (`fold 9`, no OOF). Is `0.25` optimal or over-weighted?
4. **Verification of `x444-code:8008.1` (DistilGPT2 fold 1) at `~15:55 UTC`:** Define exact pass/fail criteria for promoting the 2-fold `x444` package (and whether to run `x444-code:8008.2` or stop Colab after `8008.1`).
5. **Final 2-pick selection strategy:** Across all 31 already-scored submissions + today's new submissions, which 2 files give the highest expected private ROC AUC with hedge against public/private shakeup?

---

## 6. Key Files for Deep Inspection

- `PIPELINE/state.json` — structured metadata & comparisons for every model and package
- `PIPELINE/queue.json` — full queue definitions
- `SHARED/results.json` & `SHARED/submissions.json` — full OOF history and submission log
- `HANDOVER/RESEARCH_LESSONS.md` — empirical findings (what worked and what failed)
- `ANTIGRAVITY/STATUS.md` — live Colab run log
- `EXEC/colab_run.py` — active Colab driver & queue (v28)
