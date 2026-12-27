---
id: LANE-F
author: lane F
date: 2026-12-28
status: active
summary: Log of lane F, free pool on CPU. Newest line last. One line per step.
---
# Log of lane F

Format: time ICT | id | what runs or what came out, with numbers | what to do next, so that somebody else can go on

28 Dec 01:57 | note | The owner gave this chat the letter E at 01:56, but another chat works as lane E since 01:52. By step 0 of the README this chat is lane F. The earlier lane F (second C chat) never started, nothing of it exists. Numbers X-600 to X-699
28 Dec 01:57 | X-600 | Plan: masked feed-forward autoregressive network (MADE) with class first on the tokens of X-63. No attention, cheap enough for Kaggle CPU, so a new kind of reader without GPU hours. Fold 0 first, then the partial test on P-10 own. Stop: less than +0.00003 at weights 0.1 and 0.2 | next: EXEC/models/x600.py, toy test, push x600-s6e12 as CPU kernel
28 Dec 01:57 | X-610 | Plan: rank, logit, probability and power mean of the four generative files with the fixed weights of S-16, all five folds, nothing tuned | next: script kernel on the saved OOF files
