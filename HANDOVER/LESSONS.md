---
id: HANDOVER-LESSONS
author: Claude (lane A)
date: 2026-12-28
status: active
summary: What five days of research taught, with the number behind each lesson.
---
# Lessons

## About the data

- 699689 train and 299867 test rows, 27 columns, 17.79 percent Yes, no missing values. Made by a generator from a small public table of 5000 rows (uditjain13/employee-attrition-and-hr-analytics-2026, CC0). Train and test cannot be told apart (AUC 0.497), random folds are honest.
- The signal is close to additive. Pairs and deeper trees add nothing (X-09, X-11, X-14).
- The class rate moves in steps at whole numbers. Splitting a number with one decimal into an integer and a decimal token gave the largest single jump of all: 0.836040 to 0.837280 (X-55 to X-63). **How the values are written matters more than the size of the network.**
- Noise: standard error of one OOF AUC 0.0006 to 0.0007, but paired differences of 0.00003 are visible because the rows are the same. Look at all five folds.

## What works

- Generative models: learn p(row | class) token by token, class first, score = prior + sum of log p(token | Yes) - log p(token | No). They read the data in another way than trees and lift every blend.
- Averaging: more column orders, more seeds, averaged weights (EMA). X-46 with one seed 0.835662, four seeds 0.836040.
- GPT-2 small, pretrained, first 60 epochs on the 5000 original rows with shuffled columns, then 5 epochs on the competition rows, one fixed order (X-71): alone 0.836872, below X-63, but it adds 0.00025 to X-63 at weight 0.3 and 0.000126 to the stack of 35 models. The second order adds another 0.00006.
- Very shallow trees that start from an additive logit on nested target encodings (X-23) are the best trees: 0.836715, bagged and with 90 percent of the rows 0.836921.
- Four generative models with fixed weights (0.3 X-63, 0.3 X-64, 0.2 X-71, 0.2 X-72) equal the whole stack, OOF and public (S-16, 0.83891).

## What does not work, do not repeat

- More trees, more small networks on the same encodings, more bagging: every blend of them ends near 0.83696 (V-10 to V-14).
- Second-level models on the evidence of X-63 (X-67, X-68, X-69): 0.8373 at best, no gain in the stack. The evidence must get better, not the model on top.
- Soft labels on test rows (X-19, X-20), unlabelled rows in the generative phase (X-45, slightly worse), value counts (X-22), hierarchical encodings (X-33), factorization machines (X-13), AUC-gradient refinement (X-08), RealMLP on tokens alone (X-32, overfits after 2 epochs).
- Training on all rows instead of 80 percent (X-74): same public score.
- Another place for the class token (X-65): correlation 0.997 with X-63, no gain.
- Heavy dropout and weight decay in the transformer (X-40): worse than averaging orders.
- Files that reorder test rows by the public scores of many files: high public score, their author expects a loss of 0.0013 to 0.0022 on the private part.

## About stacks and public models

- Ridge logistic stack on normal scores inside each fold, `EXEC/public/robust.py`. Own models ridge 0.0001, with public models 0.001. Without ridge the weights reach a sum of 53 and cancel, OOF looks better and is not (P-03).
- Health check: spread of the correction on test over spread on OOF, 0.90 is healthy here. Sum of absolute weights below 8.
- Some public OOF files carry label information or use 10 folds. Dropping them moved the stack from 0.837943 to the honest 0.837831 (P-06).
- OOF gains arrive on the public board: +0.000126 became +0.00009 (P-09 to P-10).
- Files of one family are too alike: paired spread 0.00002 to 0.00004 (Q-01). Only a new kind of reader gives a real second chance.

## About machines

- GPT-2 fold: T4 5.4 to 6 h and 7.2 to 7.9 CU. X-63 with 4 seeds: 63 min a fold on L4. T4 has no bfloat16, so JAX code belongs on TPU, L4, A100, and the torch script on T4.
- A Colab session ends within about 40 minutes when nobody watches it (26 Dec, 3 h 42 min lost). Antigravity has about 16 h of machine time a day, reset 15:00 ICT. Save every fold when it is done.
- Colab often answers HTTP 503 for A100, L4 and v6e-1 TPU. T4 comes at once. Colab has an empty folder `/kaggle/input`, so do not use it to detect Kaggle, use the variable KAGGLE_KERNEL_RUN_TYPE.
- Kaggle allows one TPU batch session at a time. The first one has waited in line since 27 Dec 12:45 ICT.
- Internet is off in our Kaggle kernels. Weights come from data sets (GPT-2: steubk/gpt2-openai).
- Predictions of a kernel vanish from reach only if you push the slug again with a script that does not write them. Use a new slug for a new experiment.
- Very long log lines are dropped by GitHub, 30000 characters is safe.
- After an edit of harness or model the hash in the fold files changes, so old and new folds never mix. Do not work around it without a line-by-line diff.
