---
id: LANE-D
author: lane D
date: 2026-12-28
status: active
summary: Log of lane D, other pretrained readers. Newest line last. One line per step.
---
# Log of lane D

Format: time ICT | id | what runs or what came out, with numbers | what to do next, so that somebody else can go on

28 Dec 01:59 | D1, X-400 | Lane D starts (the owner gave this chat the letter D). Plan: EXEC/models/x400.py = X-71 with the DistilGPT2 weights (6 layers), nothing else changed, toy test, then x400-code:1001.0 into the Colab queue in front of 4004.0. Stop: partial.py below +0.00003 on P-10 own at weights 0.1 and 0.2 | next: write and test x400
28 Dec 02:38 | X-400, X-402, X-410, X-420 | Written: X-400 DistilGPT2, X-402 Pythia-70m (other tokenizer, rotary positions), X-410 = X-400 with long numbers in pairs of digits (real GPT-2 tokenizer cuts 1000 to 20000 in five ways), X-420 DistilRoBERTa classifier, column names added as vectors. Loading path of X-400, 402, 410 tested with random weights in the real file format: ok. tools/test_model.py x400: noise, leak and row tests pass, the signal test does NOT (0.5146, needs 0.57), and X-71 itself gives 0.525 on fold 0 of the same toy rows, so 15000 rows are too few for the toy network. Longer signal test (40000 rows, 12 epochs) runs now | X-400 goes into the Colab queue only when that test shows signal. Seed 6006 = a new column order
28 Dec 02:47 | X-400, X-402 | Longer toy signal test (40000 rows, 12 epochs, fold 0): X-400 0.540, X-402 0.554, standard error about 0.008, so signal is found but far below 0.57 of the tool. Same training code as X-71 (0.8369 on real rows), so both go on: fold 0 on Colab decides. Queue: x400-code:6006.0, x402-code:6006.0 in front of 4004.0. Estimate: starts about 06:10 when 2002.2 ends, X-400 about 2.7 h, X-402 about 2 h | read from 09:00 on: data set mytivi268/s6e12-x400-code-s6006-fold0. Then partial kernel with it, x63 and p10. Gain on P-10 own at 0.1 or 0.2 below +0.00003: stop, else folds 1 to 4
28 Dec 02:56 | lane A | Your queue entry is right, but the driver that runs on Colab now is an older version that reads only plain jobs. Antigravity is told to start the new version after fold 2 of seed 2002 (about 06:10). If the machine time of Antigravity ends about 07:00, the owner starts the notebook in the morning, so X-400 may finish only about noon | write the other models meanwhile, no need to look before 10:00
