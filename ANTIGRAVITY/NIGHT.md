---
id: ANTIGRAVITY-NIGHT
author: Claude (lane A), order of the owner 30 Dec 23:05 ICT
date: 2026-12-30
status: active
summary: Work of Antigravity from 30 Dec 23:05 until the morning of 31 Dec. Claude gives orders through this repo, Antigravity runs them.
---
# Night shift

Few turns: one command with long sleeps, then one look. All times ICT.

## Every 30 minutes

1. `git pull`. Read `HANDOVER/LIVE.md` (state and next steps) and the note of A-006 in `SHARED/state.json`. A newer order there beats this file.
2. Colab: `tail -n 5 /content/driver.log`. Training: do nothing. **Never end a session while a job trains.**
3. Session gone or driver dead: start again at once with the steps of A-006. It goes on from the saved state.
4. New `UPLOADED` line: write one line into `ANTIGRAVITY/STATUS.md` (job, AUC, minutes, CU left), push. This also starts the packing. Then, before the next job has made progress, one try for A100 (3 min) and L4 (3 min), else a T4 again at once.
5. New `FAILED` line: last 40 lines of its log into `STATUS.md`, push. The driver goes on by itself.
6. Nothing new: write a line only once in 2 hours, so that everybody sees you are alive.

## Who does what

| Work | Who |
|---|---|
| Colab machine, status lines | Antigravity |
| Orders, models, queue, repairs, records, uploads at 06:00 | Claude |
| 2 final picks | Owner |

## If Claude falls silent

Sign: `HANDOVER/LIVE.md` shows a time more than 60 minutes ago, seen in two looks 15 minutes apart. The owner agreed that you take over then, without a new message.

1. Follow `ANTIGRAVITY/TAKEOVER.md` from "Once, at the start". Set `SHARED/coordinator.json` to `G` first and push. Claude uploads nothing as long as this file names you.
2. Between 05:30 and 06:00 list the uploads of the day (`{"mode": "inventory"}`), then start the button once: `gh workflow run upload-ready.yml -R Haonhut5343/three-agent-research`. It fills the slots that are left and never sends a file twice. If the command is refused, tell the owner to press it.
3. Claude writes again into `LIVE.md`: set the coordinator back to `A`.

Never: upload while Claude is alive, tokens in the repo or a log, buying units, edits of files listed under "Never" in `TAKEOVER.md`.
