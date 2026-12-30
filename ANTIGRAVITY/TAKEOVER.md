---
id: ANTIGRAVITY-TAKEOVER
author: Claude (lane A)
date: 2026-12-30
status: standby
summary: What Antigravity does when the Claude subscription of the owner has ended. Valid after the word of the owner, or tonight by the rule in NIGHT.md.
---
# Takeover by Antigravity

**Start condition: the owner writes that Claude has ended, or the rule "If Claude falls silent" in `ANTIGRAVITY/NIGHT.md` is met.** Until then you only run A-006, and you upload nothing.

## Once, at the start

1. `git pull`. Read `HANDOVER/LIVE.md` first (state of the last 15 minutes, next steps), then `AGENTS.md`, `PIPELINE/README.md` (Vietnamese guide), `HANDOVER/RESEARCH_LESSONS.md` (what works, what is closed).
2. `SHARED/coordinator.json`: set `lane` to `G`, `who` to `Antigravity`, `since` to now. Commit, push. Your job file is `EXEC/jobs/G.json`, the tool is `python3 tools/job.py G ...`.
3. List what was uploaded: `python3 tools/job.py G run '[{"mode": "inventory"}]' "Inventory"`, then read the run log on GitHub.

## Until the end (competition closes 06:59 ICT on 1 January 2027)

| Duty | How |
|---|---|
| Keep Colab training | Item A-006 in `SHARED/state.json`. A finished job makes its csv files by itself |
| Move finished models on | A push of `ANTIGRAVITY/STATUS.md` starts the workflow "Pipeline". It packs new csv files, starts waiting CPU models and moves folders in `PIPELINE/`. Its timer does not work, so push one status line after every finished job |
| Uploads, 5 per UTC day, day changes 07:00 ICT | GitHub, Actions, "Upload ready files", Run workflow (you or the owner). Empty box = next files of `PIPELINE/3_CHO_CHAM/1_NEN_NOP`. All slots used by 06:00 ICT on 31 December, the last ones by 05:00 ICT on 1 January |
| Unclear answer of Kaggle | List the uploads again, never send twice |
| 2 final picks | The owner. Remind him before 06:59 ICT on 1 January. Candidates: `P-530-t-mix-gpt` and `S-19-P-11-own` |

## Changing the training queue

- T4 takes the line `QUEUE` in `EXEC/colab_run.py`, a big card takes `QUEUE_BIG`. X-444, X-445 and X-446 stand only in `QUEUE_BIG`, so a T4 never reaches them unless you add them to `QUEUE`.
- After an edit push the driver to Kaggle, a running machine reads it before its next job:
  `python3 tools/job.py G run '[{"mode": "push", "slug": "colab-run", "code": "EXEC/colab_run.py", "gpu": false, "kernel_sources": [], "dataset_sources": []}]' "New queue"`
- Every new column order needs a new thousand in the seed, for example `x470-code:21021.9`. Add the same job to `PIPELINE/queue.json`.

## Never

Tokens in chat, repo or logs. Buying units or paid models. Another account than `mytivi268`. Files fitted to public scores. Edits of `EXEC/harness.py`, `EXEC/models/x71.py`, `x366.py`, `x431.py`.
