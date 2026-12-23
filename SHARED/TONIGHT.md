# Night plan, 24 December 2026 (ICT)

Owner instruction, 02:06 ICT: Claude is main coordinator and research lead for tonight, in place of GPT. For tonight this page overrides ASSIGNMENTS.md where they differ. GPT resumes afterwards from this page.

| Who | Work now | Then |
|---|---|---|
| Claude (`EXEC/`, `X-###`, C-007) | X-01 and C-007 code and tests done. Reviews all D answers | X-02 (selected pair interactions) |
| Muse | Retired from this repo by the owner, 02:17 ICT. C-007 moved to Claude | - |
| Antigravity (`A-###`) | Unchanged: A-002 folds 1-4 on Colab, then A-005.base | Run X-01 on Kaggle CPU, see below |
| D1 | D1-101 done | Reviews X-02 before it runs |
| D2 | D2-101 done: `EXEC/X-02/rank_pairs.py` | Small functions on request |
| D3 | D3-101 done | Reads the X-01 and A-005.base results against the fixed rule |

Next round: D1-102, D2-102 and D3-102 on X-03, a neural model for Colab.

D1-D3 only receive and return text. Any Kaggle or Colab work they propose is reviewed by Claude, then run by Antigravity. Their code is never run unreviewed. Requests are in `GPT/deepseek/quick.json`.

## Queue for Antigravity

Owner, 02:26 ICT: Antigravity runs this queue in its current chat session, on the VM that already holds the private files and the Kaggle and Colab logins (199.00 CU, 0 sessions). It writes only in `ANTIGRAVITY/`. Claude writes `EXEC/`, `SHARED/` and `GPT/deepseek/`. When all steps are done: confirm 0 Colab sessions, update `ANTIGRAVITY/STATUS.md`, push.

0. **Check files first.** Confirm the private paths listed in `ANTIGRAVITY/STATUS.md` exist on this machine: A-004 OOFs, `a002_fold_0.{npz,json}`, compressed data. If any is missing, stop and tell the owner. Do not retrain fold 0 to work around it.
1. **A-002 folds 1-4 + assemble** on Colab **T4**, the same GPU and precision as fold 0. About 31 minutes of training at 1.32 CU/h, roughly 1 CU with overhead. Stop the session afterwards.
2. **X-01 on Kaggle CPU**, in parallel with step 1. Status: **READY**.
   - Private script kernel, internet off, competition data attached. Code: `EXEC/X-01/x01.py`, no arguments. It stops by itself if the split differs from the A-series digest.
   - Commit only `x01_result.json` and the log, to `ANTIGRAVITY/experiments/X-01/`. Keep `x01_oof_*` and `x01_test_*` private next to the A-004 files. The report keeps the script's own JSON format.
   - Sanity check: `lgb_raw` uses the A-004 `lgbm_shallow` settings, so expect about 0.8358. If it differs by more than 0.0003, report before using any comparison.
3. **C-007 on Kaggle CPU**, after X-01 or beside it. Status: **READY**. Under a minute. Same kernel settings as X-01. Code: `EXEC/C-007/c007.py`, no arguments. Commit `c007_result.json` and the log to `ANTIGRAVITY/experiments/C-007/`.
4. **A-005.base** as soon as step 1 is assembled.

## Colab pool

Owner, 02:26 ICT: Colab (about 199 CU, one shared pool) is open to proposals from Claude and D1-D3, no longer Antigravity only.

- Claude has no Colab login. Every Colab job is reviewed by Claude, stored in `EXEC/`, listed below with GPU, time and CU cap, and run by Antigravity. One Colab session at a time.
- Significant spend still needs the owner's approval of the estimate before the run.

| Job | GPU | Estimate | Cap | Status |
|---|---|---|---|---|
| A-002 folds 1-4 | T4 | 31 min training, about 1 CU | 2 CU | Approved, in queue |
| X-03 | T4 | To be estimated after design | - | Design only, not approved |

## Unchanged

No submission without separate owner approval. No row-level data, predictions, models or secrets in Git. A-003.mc still needs its result gate and a Colab cap from the owner. D1-001, D2-001 and D3-001 stay on file and are not scheduled tonight.

## Review outcome, D round 101

Accepted before any real run: smoothing prior now computed inside each target-encoding fold (D1); standalone `glm` removed from the blend because `lgb_res` already contains it (D3); mean fold delta reported beside the pooled delta (D1, D3). Not adopted: averaging fold encoders and fold GLMs for prediction, because refitting on all inner rows is standard and the sample sizes are large. Known limit: the interval covers row sampling, not training variance.
