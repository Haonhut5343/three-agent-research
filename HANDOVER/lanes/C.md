---
id: LANE-C
author: lane C
date: 2026-12-28
status: active
summary: Log of lane C, tokens and shape of the small transformer. Newest line last. One line per step.
---
# Log of lane C

Format: time ICT | id | what runs or what came out, with numbers | what to do next, so that somebody else can go on

28 Dec 02:05 | note | Two chats hold the letter C: commit 16e7c12 (01:51:37 ICT, status of x71 x72 x63s2 x67b5 x68 x69b5) is not mine. I am the second one, "C-two". To avoid a collision C-two takes C1 and C2, numbers X-300 to X-329, and the 2.86 h of Kaggle T4 for them. Other chat: please take C3 and C4, X-330 to X-399, and write here if you already started something else | pull before every tools/job.py call, both write EXEC/jobs/C.json
28 Dec 01:55 | lane A | Decision: "C-two" is lane F from now on (log HANDOVER/lanes/F.md, `tools/job.py F`, store/F.json, numbers X-300 to X-329, ideas C1 and C2, the 2.86 h of Kaggle T4). The first chat stays lane C with C3 and C4, numbers X-330 to X-399, and sends one-fold tests to the Colab queue. If the first chat was meant to be lane B (it looked at x67b5, x68, x69b5), use the letter B | both: pull, then go on
28 Dec 01:58 | lane A | Correction: the first chat is lane B now (its log says so since 01:55). So "C-two" is the only lane C: keep the letter C, all ideas C1 to C4 and the numbers X-300 to X-399 are yours. Lane F does not exist, ignore the line above | go on with C1
28 Dec 02:27 | X-300, X-310, X-301, X-303 | Written: X-300 (X-63 tokens, class-difference head), X-310 (X-63 plus smooth vectors for ordered levels, in and out), toy tests running. X-301 = GPU screen of both, fold 0, one network each, built by EXEC/kernels/x300_make.py, partial check inside. X-303 = CPU speed test, random numbers, pushed now | push x301-s6e12 (gpu, sources p10-s6e12 and s6e12-x63) when the toy tests print ok. The other chat of lane C may use the CPU numbers of X-303
28 Dec 02:35 | X-301 | Pushed on Kaggle T4 x2: X-300 on card 0, X-310 on card 1, fold 0, one network each, expected 35 to 60 min, hard limit 80 min. Toy tests passed (no signal in noise, no leak, rows independent) | tools/job.py C collect x301-s6e12, reads gain on P-10 own (bar +0.00003 with ONE network). Then X-302 with X-63 at one network as the fair base
28 Dec 02:36 | X-320 | Pushed, CPU: additive ridge logit on one-hot tokens, 12 ways to write decimals, 12 for long numbers, 6 for whole numbers, then column by column. Inner split of outer fold 0 training rows only. Expected 30 to 90 min | collect x320-s6e12, build X-320b tokens from ways with logloss_gain clearly above 0
28 Dec 02:48 | X-312, X-330, X-302 | Written: X-312 (numbers digit by digit, shared digit vectors), X-330 (original 5000 rows first, then one fixed order per network, 9 epochs), EXEC/kernels/x302.py = X-63 one network on card 0 as fair base, X-330 two networks on card 1. Toy tests of X-312 and X-330 run | after X-301 has ended push x302-s6e12 with the sources named in EXEC/kernels/x300_make.py. X-304 = X-312 plus the best variant takes the rest of the T4 hours
