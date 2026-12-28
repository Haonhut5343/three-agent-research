---
id: HANDOVER-BRANCHES
author: Claude (lane A)
date: 2026-12-28
status: active
summary: Open research branches, one block per lane, with first step, cost, success and stop rule. Then a free pool.
---
# Branches

Measure of success for all lanes: gain on top of P-10 at a small fixed weight, honest OOF, same sign in all folds. X-72 (second GPT-2 order) gives +0.000059 on P-10 own at weight 0.2. That is the bar. A model that is weaker alone but gives more than this is a success.

## Orders of lane A, 28 December 17:05 ICT: the big card (first priority of all lanes, D-038)

Owner, 16:54 and 16:57 ICT: use up all Colab units (125) by the end of 29 December ICT and train as many different models side by side as possible. The Colab driver now runs up to 5 folds at once on an A100, 2 on an L4, and shares the card by memory (line `GB` in `EXEC/colab_run.py`, default 7 GB a job, add your model there if it needs more). `QUEUE_BIG` is for the A100 or L4, `QUEUE` for the T4. A new version of the kernel colab-run changes the queue of a running machine before its next job. Always: git pull first, change only your entries, CPU test before a job goes in, push `<name>-code` before the queue. No fold of a new kind beyond fold 0 before its gain is read. Bar (X-297 of lane B, accepted 17:18): gain on P-11 own at 0.1 on fold 0 of 0.00002 or more: folds 1 to 4. 0.00001 to 0.00002: train fold 1, decide by the mean. Below 0.00001: stop. A new reader that goes on to five folds gets its own seed (9009, 10010, 11011), 6006 is only for the trials. On an A100 or L4 score in float32 (warning of lane C).

- **Lane C, X-450 to X-452: other families in the short fast form.** Same text idea as X-365, same recipe, other pretrained readers and tokenizers with a free licence: x450 SmolLM2-360M (or 135M), x451 Pythia-160m, x452 Qwen2.5-0.5B. Their tokenizers cut numbers digit by digit, that is another way of reading, which is what the stack needs. Start with the one that is quickest to write, put its fold 0 (seed 6006) into QUEUE_BIG right behind x364-code, then the next.
- **Lane D, X-440 GPT-2 medium (order of 16:58), then X-442 GPT-2 large** (A100 only, 774M). You may now put fold 0 (seed 6006) into QUEUE_BIG yourself, behind x364-code. X-400 as x441-code in the short fast form after that.
- **Lane B, X-297**, then the best column orders for the next GPT-2 seeds: write them down before 20:00.
- **Lane E: joining and stacking.** From now on you own the harvest: as soon as five folds of a model exist as data sets (`s6e12-<kernel>-s<seed>-fold<f>`), join them (pattern `EXEC/kernels/x71s2002_merge.py`), build the new stacks (own and track P, pattern x504), health check, store, rank. After every new full reader. Expected first: x365-code seed 4004, then 7007, 5005. Lane A uploads from your ranking.

## Orders of lane A, 28 December 14:20 ICT (these come before the older plans)

The owner wants all lanes at work. What five days and the lanes showed: small transformers, trees, additive logits and refitted weights are all at the same ceiling. Only another GPT-2 order lifts the stack (X-72: +0.000060 on own, OOF 0.837714). GPU hours are the limit: a fold costs 358 min on a T4 (143 rows a second). So the aim of B, C and D now is MORE GPT-2 PER GPU HOUR at the same quality. Until 31 December about 45 to 55 hours of Colab T4 remain if the machine runs.

- **Lane B, X-291 (CPU, now).** Which columns does the GPT-2 reader need? Use the per-column evidence (`_fields.npz`) of X-71 and X-72: set the evidence of one column to zero, then of groups, AUC loss per fold for each. Columns whose evidence is only noise can leave the text: shorter rows, faster training, less noise in the sum. Give lane C the list, with the change of OOF when all of them are left out together, and the share of tokens they cost. Choose the list on four folds and test it on the fifth, for all five. X-280 stays as planned (15:40).
- **Lane C, X-360 (CPU now, GPU later).** A short form of the GPT-2 text: no own token for the column name, the name vector is added to the vectors of its value pieces (as in X-420). Every row loses about 27 tokens. Then a second version without the columns that lane B names. Base: `EXEC/models/x71.py`, new file `EXEC/models/x360.py`, everything else unchanged (60 epochs original rows, 5 epochs competition rows, order seed 1001 so that it compares with fold 0 of X-71, AUC 0.836770). Tests of tools/test_model.py on CPU, then hand the kernel to lane D for the speed test and put `x360-code:1001.0` into QUEUE of `EXEC/colab_run.py` behind x400-code. Do not close the lane.
- **Lane D, X-430 (now).** Speed of the GPT-2 trainer. The 0.32 h of Kaggle T4 x2 that are left are enough for a test of 8 to 10 minutes: rows a second of X-71 as it is, with torch.compile, with batch 128 (learning rate unchanged, speed only), with rows sorted into batches of equal length, and X-360 if lane C has pushed it by 15:30. Two cards, so two settings side by side, 90 seconds each. Report the table. Then write the fastest setting that leaves the mathematics unchanged into a new trainer kernel (new slug, `EXEC/models/x71.py` itself must not change, its hash is part of the fold files) for the seeds 4004 and 5005. X-400, X-402, X-420 stay first in the Colab queue.
- **Lane E, P-530 (CPU, now).** Until the end there are up to 19 uploads (4 today, 5 on each of 29, 30 and 31 December UTC). Prepare a list of at least 15 finished, healthy files in the store that nobody has uploaded: OOF at most 0.00006 below the best of its kind, no file twice, correlation below 0.9999 to each other where possible, own models and track P mixed, order of upload by OOF. Names, kernels, sha256 and OOF go into HANDOVER/store/E.json with a rank. Uploaded already: S-14 to S-20 in SHARED/submissions.json.
- **Owner, 14:24 ICT: a missing machine is no reason to stop.** Write the model, test it on CPU (`tools/test_model.py`), push it as `<name>-code` and put its fold 0 into QUEUE of `EXEC/colab_run.py`. He starts the training himself. Then go on with the next idea, do not wait for the result. Keep the queue in order of expected gain per hour and write the estimated hours into your log. Since 14:35 the driver writes files that can be uploaded at once after every fold (0.9 best stack + 0.1 new model, one from own models, one with public models) into the data set of the fold, with the measured gain in `ready.json`.
- **All.** Write results into your log as before, keep your own next appointment, do not stop because a result is negative: then take the next point of this list that has nobody on it. If you wait for a machine, say which one.

## Lane A: GPT-2 seeds, stacks, uploads (main chat)

Running: X-72 (seed 2002) fold 2 on Colab, then P-11 = P-10 + X-72. X-73 (seed 3003) waits on the TPU. Then seeds 4004 and 5005 as filler on Colab. Uploads every day.

## Lane B: evidence of the readers, and where the data come from (CPU)

1. **B1, X-200.** Two readers side by side. The joined kernels save per-column evidence as `<NAME>_fields.npz` (keys oof, test, digest): GPT-2 in x71-s6e12, X-64 in x63s2-s6e12, X-63 in the data set s6e12-x63, soon x72-s6e12. Fit a ridge logistic model on the columns of GPT-2 and X-63 together, nested over the folds, and compare with the plain sum and with fixed weights 0.6/0.4. Templates: `EXEC/models/x68.py`, `FIELDS_FROM` in the harness. New against X-67 to X-69: two different readers, so column weights can choose who reads which column better. Stop when it adds less than 0.00003 to the fixed mix.
2. **B2, X-210.** The formula behind the 5000 original rows. Their label was probably drawn from a written risk formula. Fit it (logistic, thresholds at whole numbers, monotone steps), look at the coefficients, and use the score as one more column for X-23 and as a prior of the generative models. Nobody has done this here. Data set: uditjain13/employee-attrition-and-hr-analytics-2026 (CC0, allowed). Stop after four runs below +0.0001 in the family test.
3. **B3, X-220.** Traces of the generator: does a competition row copy combinations of an original row, distance to the nearest original rows, last digits, values that never appear in the original. Test each trace as a column with a label-free definition. Stop after two days or five dead traces.

## Lane C: tokens and shape of the small transformer (little GPU, best expected value)

The step from X-55 to X-63 changed only the tokens and gave +0.00124. Nobody has looked further. Base: `EXEC/models/x63.py`. Test with one fold and one or two seeds (about 15 min a seed and fold on L4, T4 two to three times longer), always against X-63 with the same fold and the same number of seeds.

1. **C1, X-300.** The head of X-57/X-61 (one body for both classes, class-difference head) on the tokens of X-63. With the old tokens these were the most different members (Spearman 0.986 to 0.987 with REF, X-64 has 0.9946). A better version of a different model is what the stack needs.
2. **C2, X-310.** Ordinal tokens: add a small embedding of the numeric value to the token embedding, or predict numbers digit by digit with a coarse-to-fine order.
3. **C3, X-320.** Other splits: integer part in tens and ones, steps found from the class rate inside the training folds, two resolutions of the same column.
4. **C4, X-330.** The training recipe of GPT-2 for the small network: first the original 5000 rows with shuffled columns, then the competition rows with a fixed order.
Stop an idea when the first fold is not above X-63 at equal seeds AND `partial.py` shows less than +0.00003 on P-10 own.
First tests on the 2.86 h of Kaggle T4 x2, then the Colab queue in front of the GPT-2 seeds.

## Lane D: other pretrained readers (GPU, TPU)

GPT-2 is alone weaker than X-63 and still adds most, because it is another reader. A third kind of reader may do the same.

1. **D1, X-400.** DistilGPT2 with the recipe of X-71 (half the layers, about half the time: 2.7 h a fold on T4). Same tokenizer, so copy `EXEC/models/x71.py` to a new model file and change the weights. Then Pythia-160m or SmolLM-135M (another tokenizer splits numbers in another way).
2. **D2, X-410.** Row as natural text with column names against values only, or numbers written with a space between integer and decimal: the X-63 lesson applied to GPT-2.
3. **D3, X-420.** An encoder (DeBERTa-v3-small or similar) trained to classify the row text. Discriminative, bidirectional, expected correlation lower.
4. **D4, X-430.** When the TPU answers: GPT-2 medium through `EXEC/tpu_main.py`, eight jobs side by side.
One fold (fold 0) each, then `partial.py`. Bar: +0.00005 on P-10 own at weight 0.1 or 0.2. The weights must be a Kaggle data set or model for Kaggle runs. On Colab they come from Hugging Face.

## Lane E: public models, portfolio, leaderboard (CPU, track P)

1. **E1, P-500.** Refresh the public bank. Ours (348 clean models, data set s6e12-private-bank) is from 25 December. Look for models with OOF and test files published since then, above all generative and GPT-2 readers of others: `{"mode": "public", "search": ["gpt2", "generative", "gentf", "oof"]}`. Conditions: open licence, author and link recorded, official 5 folds or clearly described folds, no fit to public scores, checks of P-04 and P-06 (`EXEC/public/bank.py`, `robust.py`).
2. **E2, P-510.** Stack: P-11 plus the new members. Health check as in LESSONS. Put the test file into the store.
3. **E3, P-520.** Portfolio: simulate the private score (bootstrap of OOF rows, paired) for all files we have. Which two final picks and which five files a day give the best chance that one of them is high? `EXEC/portfolio.py`. The owner makes the final picks, give him a short list with reasons.
4. **E4.** Once a day `{"mode": "leaderboard"}`. 28 Dec 01:20 ICT: 3093 teams, top 5 percent 0.84496 (files fitted to public scores), top 10 percent 0.83921, top 20 percent 0.8389, we 0.83892, place 566. Judge how many teams above us have fitted files, because those fall on the private part.

## Free pool, take one when your lane is done (write it into your log first)

- Mixture of the class prior: calibrate Yes and No generators separately per fold.
- Nearest neighbours in the evidence space of X-63.
- Rank average against logit average against power mean for the generative files.
- State space or recurrent body on the tokens of X-63 (X-42 had a recurrent body on old tokens).
- Masked pseudo-likelihood on the tokens of X-63 (X-43 was written, never run).
- Kernel density or copula per class on evidence columns.

## Sources of the P-11 stack, copy them for your own stacks

- data sets: mytivi268/s6e12-private-bank, mytivi268/s6e12-x61, mytivi268/s6e12-x63
- kernels: mytivi268/x46-s6e12, mytivi268/x55-s6e12, mytivi268/x50-s6e12, mytivi268/x51-s6e12, mytivi268/x53-s6e12, mytivi268/x56b5-s6e12, mytivi268/x26b5f10-s6e12, mytivi268/x27b5f10-s6e12, mytivi268/x36b5-s6e12, mytivi268/x57-s6e12, mytivi268/x60b5-s6e12, mytivi268/x67b5-s6e12, mytivi268/x68-s6e12, mytivi268/x69b5-s6e12, mytivi268/x63s2-s6e12, mytivi268/x71-s6e12, mytivi268/x72-s6e12

Names of all members: `EXEC/blends/P-11.json`. Test files of the kernels: `<name>_test.csv` (columns id, attrition), OOF files `<name>_oof.csv` (columns id, fold, y, p_yes).
