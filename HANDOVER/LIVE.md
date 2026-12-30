---
id: LIVE
author: Claude (lane A), written by a script at every 15-minute check
status: active
summary: State of the moment. Older than 60 minutes = Claude is probably gone, the owner decides who takes over (ANTIGRAVITY/TAKEOVER.md).
---
# Live state

**Written 2026-12-31 00:24 ICT.** Competition closes 06:59 ICT on 1 January 2027.

## In progress and next step

- Colab: hunt at 22:39 ICT gave no A100 and no L4, back on a T4 with 91.73 CU, x470-code:5005.2 goes on from the state of 22:01, end now expected about 02:30 ICT. Then read `ready.json` in its data set: `gain_by_fold`, `fine_tuning_wins`.
- Owner order, 30 Dec 22:57: never stop a running training for a bigger card. A100 and L4 are asked for only between two jobs. Use the units left as far as that allows (wish of 22:10: by 12:00 ICT on 31 Dec).
- Night shift of Antigravity since 23:05 ICT: orders in `ANTIGRAVITY/NIGHT.md`. Claude keeps uploads and queue while this file is fresh.
- X-610 folds 0 to 4 run on Kaggle CPU until about 04:00 to 05:30 ICT, X-611 joins them (start of the workflow Pipeline needed).
- 06:00 ICT on 31 Dec: fill all upload slots that are left, new files with a gain first, then READY.
- 31 Dec 20:00 ICT: plan of the last day, last uploads by 05:00 ICT on 1 Jan, owner picks 2 finals.
- Open question to the owner: automatic uploads by GitHub at 06:00 and 05:00? No answer yet.

## Uploads

- UTC day 2026-12-30: 1 of 5 known as used (S-39). List them on Kaggle before you upload.
- READY, in order: S-29, S-30, S-31, S-32, S-33, S-34, S-35, S-36, S-37

## Colab

- Last report: - A-006 | night shift ack 17:07 UTC (31 Dec 00:07 ICT) | read ANTIGRAVITY/NIGHT.md, watching a006 (Tesla T4 Standard, x470-code:5005.2 running, 1.32 CU/hr) and HANDOVER/LIVE.md until ~07:30 ICT | 89.86 CU left
- T4 queue: x470-code:5005.2,x470-code:14014.9,x470-code:4004.9,x470-code:11011.9,x470-code:12012.9,x470-code:15015.9,x470-code:17017.9,x470-code:5005.3,x470-code:5005.4

## Models of the belt

- X-470-s5005-f2: waiting
- X-470-s14014-f9: waiting
- X-470-s4004-f9: waiting
- X-470-s11011-f9: waiting
- X-470-s12012-f9: waiting
- X-470-s15015-f9: waiting
- X-470-s17017-f9: waiting
- X-470-s5005-f3: waiting
- X-470-s5005-f4: waiting
- X-444: waiting
- X-446: waiting
- X-445: waiting
- X-610-f0: trained, 30/12 22:40
- X-610-f1: trained, 31/12 00:07
- X-611: waiting
- X-610-f2: running
- X-610-f3: running
- X-610-f4: running
