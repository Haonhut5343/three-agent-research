# Night plan, 24 December 2026 (ICT)

Owner instruction, 02:06 ICT: Claude is main coordinator and research lead for tonight, in place of GPT. For tonight this page overrides ASSIGNMENTS.md where they differ. GPT resumes afterwards from this page.

| Who | Work now | Then |
|---|---|---|
| Claude (`EXEC/`, `X-###`) | X-01 design, code, tests. Reviews all D answers | X-02 (selected pair interactions) |
| Antigravity (`A-###`) | Unchanged: A-002 folds 1-4 on Colab, then A-005.base | Run X-01 on Kaggle CPU, see below |
| D1 | D1-101: hostile leakage and bug review of X-01 | Reviews every new script before it runs |
| D2 | D2-101: pair-interaction score test for X-02 | Small functions on request |
| D3 | D3-101: failure modes and decision table | Reads each result against its fixed rule |

D1-D3 only receive and return text. Any Kaggle or Colab work they propose is reviewed by Claude, then run by Antigravity. Their code is never run unreviewed. Requests are in `GPT/deepseek/quick.json`.

## Queue for Antigravity CLI

The chat session stopped safely at 02:09 ICT (`325f90c`), 0 Colab sessions open. The CLI takes over when the owner starts it.

0. **Check files first.** Confirm the private paths listed in `ANTIGRAVITY/STATUS.md` exist on this machine: A-004 OOFs, `a002_fold_0.{npz,json}`, compressed data. If they are missing, the CLI is on another machine: stop and tell the owner. Do not retrain fold 0 to work around it.
1. **A-002 folds 1-4 + assemble** on Colab **T4**, the same GPU and precision as fold 0. About 31 minutes of training at 1.32 CU/h, roughly 1 CU with overhead. Stop the session afterwards.
2. **X-01 on Kaggle CPU**, in parallel with step 1. Status: **WAIT** until this line says READY (D1 review pending).
   - Private script kernel, internet off, competition data attached. Code: `EXEC/X-01/x01.py`, no arguments. It stops by itself if the split differs from the A-series digest.
   - Commit only `x01_result.json` and the log, to `ANTIGRAVITY/experiments/X-01/`. Keep `x01_oof_*` and `x01_test_*` private next to the A-004 files. The report keeps the script's own JSON format.
   - Sanity check: `lgb_raw` uses the A-004 `lgbm_shallow` settings, so expect about 0.8358. If it differs by more than 0.0003, report before using any comparison.
3. **A-005.base** as soon as step 1 is assembled.

## Unchanged

No submission without separate owner approval. No row-level data, predictions, models or secrets in Git. A-003.mc still needs its result gate and a Colab cap from the owner. D1-001, D2-001 and D3-001 stay on file and are not scheduled tonight.
