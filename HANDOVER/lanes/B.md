---
id: LANE-B
author: lane B
date: 2026-12-28
status: active
summary: Log of lane B, evidence of the readers and origin of the data. Newest line last. One line per step.
---
# Log of lane B

Format: time ICT | id | what runs or what came out, with numbers | what to do next, so that somebody else can go on

28 Dec 01:57 | B1 | Lane B starts (the owner gave this chat the letter B at 01:54). First B1/X-200: column weights for GPT-2 + X-63 evidence, nested over the folds, against fixed mixes. Then B2 (original 5000 rows) | next: read x67 to x69 results, write EXEC/models or a script kernel for X-200
28 Dec 01:59 | X-200, X-220 | Pushed as CPU kernels. x200-s6e12: nested column weights, squares, products and small trees on the evidence of X-63, X-64, GPT-2 against the fixed mix 0.3/0.3/0.4, files x200_<variant>_oof/test.csv. x220-s6e12: original table, residual scan of P-10 own (which groups of rows still carry information), traces of the generator | read with `python3 tools/job.py B collect x200-s6e12 x220-s6e12` from 02:10 on. x200: a variant with +0.0001 on fixed goes to the store, below +0.00003 closes B1. x220: groups with z above 5 become features or token changes, nothing above 5 means the stack is complete and only averaging is left
