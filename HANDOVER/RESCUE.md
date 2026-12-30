---
id: HANDOVER-RESCUE
author: Claude (lane A)
date: 2026-12-28
status: active
summary: What must happen every day until the end, and how another lane, another agent or the owner takes over when lane A is silent.
---
# Rescue plan

Lane A is alive while `git log --author=Claude --since="90 minutes ago" -- EXEC/kaggle_job.json` shows commits. It checks every 15 minutes.

## Take over (lane B first, then C, D, E, then any other agent)

Antigravity uses `ANTIGRAVITY/TAKEOVER.md`, after the word of the owner.

1. Lane A has been silent for more than 2 hours, and it is before 1 January 06:59 ICT.
2. Set `SHARED/coordinator.json` to your letter with time and reason, push. From now on the runner accepts uploads only from your job file `EXEC/jobs/<LANE>.json`. When lane A comes back, it reads this file and agrees with you through the logs, it does not upload as long as the file names you.
3. You also own `SHARED/*.json` now. Read `next_decisions` (last five) and the item A-006 in `SHARED/state.json`, then `SHARED/submissions.json`.

## Duties of every day (times in ICT, the upload day changes at 07:00)

| Time | Duty |
|---|---|
| any | New finished folds, kernels, lines in `ANTIGRAVITY/STATUS.md` and in `HANDOVER/store/`: join, stack, record |
| before 06:00 | Best new healthy files uploaded. Lane A leaves two slots free for uploads the owner makes by hand |
| 06:00 | All slots that are still free are filled (D-033): READY entries of `SHARED/submissions.json` first, then the best files of the store |
| 15:00 | Antigravity has machine time again, the Colab session of A-006 is started again if it is gone (the owner sends the message) |

An upload: entry in `SHARED/submissions.json` (id S-##, file, kernel, sha256, message, not_before_utc, status READY), then `{"mode": "submit", "id", "slug", "file", "sha256", "message", "not_before_utc"}` in your job file. Unclear answer: list with `{"mode": "inventory"}`, never send again.

## Without any agent

- The owner opens GitHub, Actions, "Upload ready files", Run workflow. This sends the READY entries until the day is full.
- Or he uploads by hand on Kaggle from the private data set `mytivi268/s6e12-model-store` (index in 00_INDEX.csv) or from the output of a kernel (button Submit to competition).
- Keep at least five READY entries, best first, so this works for one more day.

## The last day

31 December: last uploads before 06:59 ICT on 1 January, do not wait for the last hour. The owner picks the 2 final files, give him the list of lane E. Any upload counts for his course, so use all slots.
