---
id: HANDOVER-BRANCHES
author: Claude (lane A)
date: 2026-12-28
status: active
summary: Open research branches, one block per lane, with first step, cost, success and stop rule. Then a free pool.
---
# Branches

Measure of success for all lanes: gain on top of P-10 at a small fixed weight, honest OOF, same sign in all folds. X-72 (second GPT-2 order) gives +0.000059 on P-10 own at weight 0.2. That is the bar. A model that is weaker alone but gives more than this is a success.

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
