---
id: HANDOVER-FOR-GPT
author: Antigravity (coordinator G)
date: 2026-12-31
status: active
summary: Full project handover, measured results of 2026-12-31, live Colab state, and proposed Top-5 submission plan for GPT to audit and evaluate before final UTC 2026-12-31 uploads.
---
# Handover for GPT — Audit & Plan Evaluation

**Written:** `2026-12-31T14:24Z` (`21:24 ICT`).
**Competition:** `playground-series-s6e12` (binary classification, ROC AUC; `699689` train / `299867` test; 5-fold stratified split digest `6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67`).
**Deadlines:**
- Owner target for today's 5 submissions: `2026-12-31 17:00 UTC` (`24:00 ICT`).
- Competition closes (and owner confirms 2 final picks): `2026-12-31 23:59 UTC` (`2027-01-01 06:59 ICT`).

---

## 1. Governance, Coordinator State, and Hard Rules

- **Coordinator:** `SHARED/coordinator.json` is set to `G` (Antigravity) because `HANDOVER/LIVE.md` (Claude lane A) has not updated since `2026-12-31 00:56 ICT`.
- **Owner authorization (`2026-12-31 06:40 UTC`):** Owner granted autonomous execution for training, queue prioritization, and selecting/submitting the top 5 files before `24:00 ICT`, with Windows desktop toast notifications on major events.
- **Non-negotiable rules (`AGENTS.md`, `SHARED/submissions.json`, `SHARED/decisions.jsonl` D-027, `ANTIGRAVITY/TAKEOVER.md`):**
  1. **Single verified Kaggle account `mytivi268` only.** No multi-account rotation to bypass the 5/day UTC team quota.
  2. **Max 5 submissions for UTC day `2026-12-31`** (0/5 used so far; verify with `inventory` before uploading).
  3. Never commit tokens, credentials, row-level data, or model weights. Exception D-042: `submission.csv` inside `PIPELINE/` package folders written by the Pipeline workflow.
  4. Never buy Colab compute units.
  5. Always run `python3 tools/check_repo.py` before pushing (must print `OK`).
  6. Never report unmeasured numbers; mark estimates as estimates.

---

## 2. Live Compute & Training State (`2026-12-31T14:24Z`)

- **Kaggle:** All queued Kaggle jobs (`X-610-f0..4`, `X-611`, `X-461` TPU, `X-612`) are `da_train` in `PIPELINE/state.json`.
- **Colab (`a006` — Tesla T4 Standard, `1.32 CU/hr`, `66.58 CU` remaining at `14:14 UTC`):**
  - Currently running **`x444-code:8008.1`** (DistilGPT2, fold 1) via `colab-run` kernel v28 (`EXEC/colab_run.py`).
  - Progress at `14:14 UTC`: Part 1 complete (`18720/18720`, `374 rows/s`, loss `1.7541`); Part 2 running (`step 200/43730`, loss `0.9063`).
  - Estimated completion: `~15:55 UTC` (`22:55 ICT`) — about 65 minutes before the `24:00 ICT` submission target.
  - Background keep-alive watcher is active locally (checks `/content/driver.log` every 5 min for `UPLOADED` / `FAILED` / session drop).
- **Hardware availability note:** Parallel A100/L4 allocation while T4 is active returns `Allocation refused (precondition failed)` (1-GPU-session concurrency limit). Between-job hunts (90s A100 std + 90s A100 `--high-mem` + 180s L4) timed out at `06:22 UTC`, `07:36 UTC`, and `13:58 UTC`, so Colab is effectively T4-only right now.

---

## 3. Measured Results from Today (`2026-12-31`)

Based on `HANDOVER/RESEARCH_LESSONS.md` ("a new kind of reader is more promising than another way to combine existing ones"), Antigravity prioritized three directions on T4: (1) completing all-rows GPT-2 column orders `4004.9` & `11011.9`, (2) screening a new tokenizer/pretrain family (`X-446` Pythia-70m), and (3) screening a distilled architecture (`X-444` DistilGPT2).

| Job | Runtime (T4) | Measured Result | Decision / Output |
|---|---:|---|---|
| `x470-code:4004.9` | 157 min (resumed) | All-rows (`699689`), `260 rows/s` | Packed `X-470-3orders-own` & `X-470-3orders-public` (share `0.20`) |
| `x446-code:16016.0` (Pythia-70m, fold 0) | 67 min | Fold 0 AUC `0.829104`; own `-0.000062`, public `-0.000061` | **DROPPED** (`WEAKER THAN THE STACK`, stopped after 1 fold) |
| `x444-code:8008.0` (DistilGPT2, fold 0) | 115 min | **Fold 0 AUC `0.836981`** (`514 rows/s`); **own `+0.000029`, public `+0.000015`** | **BREAKTHROUGH** — packed as `S-43` (`x444-1orders-own`, #2 in `1_NEN_NOP`) & `x444-1orders-public`; queued fold 1 (`8008.1`) |
| `x470-code:11011.9` | 259 min | All-rows (`699689`), `263 rows/s` | Packed as `S-44` (`X-470-4orders-own`, #1 in `1_NEN_NOP`, share `0.25`) & `X-470-4orders-public` |

**Why `X-444` (DistilGPT2) matters:**
- Half the runtime of GPT-2 small (115 min vs ~250 min per fold on T4).
- Standalone fold 0 AUC `0.836981` beats GPT-2 small (`0.836872`).
- Marginal fold 0 gain (`+0.000029` on `P-11 own`, `+0.000015` on `P-11 public`) exceeds GPT-2 order 5005 fold 0 (`+0.000021` own, `+0.000006` public).

---

## 4. Current Scored Baseline (`PIPELINE/4_DA_CHAM/`, 31 submissions)

| Rank | ID / Package | Public AUC | Track / Notes |
|---:|---|---:|---|
| 1 | `S-40` `X-612-x431s9009-own-w10` | `0.83898` | Own (`0.9 P-11 own + 0.1 GPT-2 order 9009`, `+0.000022` vs P-11 own, 5/5 folds up) |
| 2 | `S-22` `P-530-t-mix-gpt` | `0.83897` | Track P (`0.8 P-513-u6 + 0.1 X-71 + 0.1 X-72`, OOF `0.837883`) |
| 3 | `S-29` `P-530-o-core` | `0.83897` | Own (8-model core stack, OOF `0.837707`) |
| 4 | `S-21` `P-530-P-513-u4` | `0.83896` | Track P (395 members, OOF `0.837900`) |
| 5 | `S-23` `P-531-p-to-nets` | `0.83896` | Track P (`0.88 P-513-u6 + 0.12` small nets, OOF `0.837876`) |
| 6 | `S-19` `P-11-own` | `0.83896` | Own (ridge 0.0001, OOF `0.837714`) |

---

## 5. Antigravity's Proposed Top-5 Plan for UTC `2026-12-31` (5 slots on `mytivi268`)

Target upload window: `~16:05–16:30 UTC` (`23:05–23:30 ICT`), immediately after `x444-code:8008.1` finishes and Pipeline packs the updated `x444` package.

| Slot | Package | Path | SHA-256 (verified) | Evidence | `submissions.json` status |
|---:|---|---|---|---|---|
| 1 | `X-602-auc-all-mean` | `PIPELINE/3_CHO_CHAM/2_NOP_DUOC/01_OOF-0.837909_X-602-auc-all-mean/submission.csv` | `789dfa8a63ce2f12ec86a2241a4055abc395d6ac361a5550baec87b96bfb8775` | Highest OOF in repo (`0.837909`, `+0.000009` vs `P-513-u6`, 3/5 folds, lower95 `-0.000015`); smooth-AUC objective | Not yet in `queue` (needs READY entry if selected) |
| 2 | `X-605-mean-public` | `PIPELINE/3_CHO_CHAM/2_NOP_DUOC/02_OOF-0.837904_X-605-mean-public/submission.csv` | `1ec97b73d186a6c5db52e5c388cfe8a6b9b907816f26a5c9767db3b8c0d4279c` | OOF `0.837904` (`+0.000004` vs `P-513-u6`, **5/5 folds up**, lower95 `+0.000000`); unweighted mean across stacking methods | Not yet in `queue` (needs READY entry if selected) |
| 3 | `X-470-4orders-own` | `PIPELINE/3_CHO_CHAM/1_NEN_NOP/01_OOF-chua-do_X-470-4orders-own/submission.csv` | `fb83a41d6ac9f001703951b27352010fcd1052c744b4bb920b3eed642dce7dff` | `0.75 P-11 own + 0.25` mean of 4 new GPT-2 orders (`5005`, `14014`, `4004`, `11011`); measured `+0.000024` per order on finished folds | **`S-44` READY** |
| 4 | `X-470-4orders-public` | `PIPELINE/3_CHO_CHAM/2_NOP_DUOC/44_OOF-chua-do_X-470-4orders-public/submission.csv` | `39a99d3f3e7e1e6465bc1909d739e45c5e9d0ab8448afd0939a63f4b32db3d32` | `0.75 P-11 public + 0.25` mean of 4 new GPT-2 orders; measured `+0.000012` per order on finished folds | Not yet in `queue` (needs READY entry if selected) |
| 5 | `x444` DistilGPT2 (`own`, 2-fold after `8008.1` finishes; fallback `x444-1orders-own`) | `PIPELINE/3_CHO_CHAM/1_NEN_NOP/02_OOF-chua-do_x444-1orders-own/submission.csv` (to be superseded by 2-fold package at `~16:00 UTC`) | `7ee0f0226b6c6f5a1c863fb4c1d1a0e7e39fdcb7d57f1307be12b7faf34ebd44` (1-fold) | Fold 0 AUC `0.836981`, **`+0.000029` vs P-11 own** (`+0.000015` vs P-11 public); new model family | **`S-43` READY** (1-fold); Pipeline will add updated entry after `8008.1` |

**Paused / held items:**
- 59+ remaining packaged CSVs in `PIPELINE/3_CHO_CHAM/` are intentionally held (not uploaded).
- Remaining Colab queue after `x444-code:8008.1`: `x470-code:12012.9`, `15015.9`, `17017.9`, `5005.3`, `5005.4` (and `QUEUE_BIG`-only `X-445` GPT-2 medium).

---

## 6. Audit Checklist & Open Questions for GPT

Please review and challenge the plan on these specific points before `16:00 UTC`:

1. **Redundancy vs. true upside in Slots 1–2 (`X-602-auc-all-mean` and `X-605-mean-public`):**
   - `HANDOVER/RESEARCH_LESSONS.md` notes that alternative stackers over the same ~395 members stayed within noise of `P-513-u6` (`+0.000009`, 3/5 folds, lower95 `-0.000015` for `X-602-auc-all-mean`; `+0.000004`, 5/5 folds for `X-605-mean-public`).
   - Meanwhile, our #1 public score (`S-40`, `0.83898`) and today's strongest OOF jumps came from **new generative readers** (`X-612-s9009`, `X-470-4orders`, `X-444` DistilGPT2).
   - **Question:** Should we keep both `X-602-auc-all-mean` and `X-605-mean-public`, OR replace one of them with:
     - `x444-public` (`P-11 public + DistilGPT2`, `+0.000015` fold 0), OR
     - a **new super-blend** built on Kaggle CPU (~10 min) combining `P-513-u6` (or `P-11 own`) + `X-612-s9009` + `X-470-4orders` + `X-444` (2 folds of DistilGPT2) — which would put *all* new generative signals into a single submission?
2. **Weight calibration & partial-OOF risk on `X-470-4orders-*`:**
   - `X-470-4orders` uses fixed share `0.25` (from `SHARES = "0.1,0.15,0.2,0.25"` in `EXEC/colab_run.py`). Three of its four orders (`14014`, `4004`, `11011`) are all-rows (`fold 9`, no OOF). Check whether `0.25` is optimal or too aggressive compared to `0.15–0.20` (`X-470-3orders-own` is also available as `S-42`).
3. **Consistency of `x444-code:8008.1` (DistilGPT2 fold 1):**
   - Once `8008.1` finishes (`~15:55 UTC`), verify that fold 1 confirms fold 0's gain (positive delta vs `P-11 own` and `P-11 public`) before promoting the 2-fold `x444` package into Slot 5 (or into a super-blend).
4. **Post-`8008.1` Colab decision (`~16:00 UTC` with `~64 CU` left):**
   - Stop Colab to preserve CU after the 5 submissions are uploaded, OR continue training `x444-code:8008.2` (fold 2, only ~115 min) if GPT recommends waiting until `~18:00 UTC`? Note: owner explicitly asked to submit all 5 before `24:00 ICT` (`17:00 UTC`).
5. **Final 2-pick recommendation for the owner (deadline `23:59 UTC`):**
   - Given already-scored `S-40` (`0.83898`, own) and `S-22` (`0.83897`, Track P) plus today's 5 uploads, recommend the final 2 picks following `SHARED/submissions.json` ("one safest file by OOF, one qualified file with clearly different errors").
6. **Upload mechanics check:**
   - Before any upload, run `python3 tools/job.py G run '[{"mode": "inventory"}]' "Inventory before final 5"` to verify `0/5` slots used on UTC `2026-12-31`.
   - Ensure every chosen file is registered as `status: READY` with verified SHA-256 in `SHARED/submissions.json` before triggering `upload-ready.yml` or `tools/kaggle_run.py` (`mytivi268` only).

---

## 7. Key Files to Read First

- `SHARED/protocol.json` — split, metric, decision rules
- `SHARED/submissions.json` — submission history, rules, READY queue
- `HANDOVER/RESEARCH_LESSONS.md` — full empirical record of what worked and failed
- `ANTIGRAVITY/STATUS.md` — live Colab run log
- `PIPELINE/state.json` — full inventory of models and packages
- `EXEC/colab_run.py` — Colab driver & queue (v28 on Kaggle)
