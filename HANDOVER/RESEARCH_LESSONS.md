---
title: What we learned on Kaggle playground-series-s6e12 (tabular binary classification, ROC AUC)
snapshot: 2026-12-30
audience: an AI research assistant that works for another person
purpose: knowledge only
---
# Research lessons, S6E12

## 0. How to use this file

- This is background knowledge, **not a task list and not a takeover**. The original team continues its own work. Do not act on its behalf.
- What to research, optimize or run next is decided by you together with your own owner.
- Treat the results as evidence, not as orders. Conclusions hold for this data set and our setups. Retest when your data, budget or baseline differ.
- Labels: MEASURED = from a run. ESTIMATE = forecast. GUESS = untested explanation.
- IDs such as X-63 are only names, so that sections can refer to each other.

**The five most useful points**
1. The features were exhausted early. Later gains came from models that make *different errors*, not from better tuning.
2. How numbers are written as tokens mattered more than network size.
3. A pretrained language model reading rows as text was weaker alone than our best model, yet gave the largest gain in the blend.
4. Judge a model by its gain in the blend on paired folds, not by its own score.
5. Every clever way of stacking the same members ended within noise of a plain ridge stack, or below it.

## 1. Problem and data

- 699,689 train rows, 299,867 test rows, 27 features, 17.79 percent positive, no missing values. Synthetic, generated from a public table of 5000 rows.
- Validation: 5-fold stratified, shuffled, one fixed seed for every experiment. "OOF" is the AUC over all five held-out folds. "Fold 0" numbers compare only with other fold 0 numbers.
- Train against test classifier: AUC 0.497, so random folds are honest.
- The signal is close to additive. A residual scan of the best blend (single columns, pairs, triples, digits, nearest neighbours) found nothing left.
- The original 5000 rows gave no extra signal through matching, neighbours or their labels. They were useful only as pretraining data for the generative models.
- Noise: standard error of one AUC 0.0006 to 0.0007. Paired differences on the same rows are visible from about 0.00003.

## 2. What worked (MEASURED, in order of discovery)

| Step | Idea | OOF AUC |
|---|---|---|
| 1 | Gradient boosting with target encoding nested inside the folds | 0.8361 to 0.8363 |
| 2 | Very shallow trees that start from an additive logit fitted on those encodings (X-23) | 0.836715, bagged with 90 percent of the rows 0.836921 |
| 3 | Equal rank blend of 13 bagged models of different families | 0.836966 |
| 4 | Class-conditional generative transformer (X-30 to X-55) | 0.834003 to 0.836040 alone, the first kind of model that lifted the blend again |
| 5 | The same, with each one-decimal number split into an integer and a decimal token (X-63) | 0.837280, a single model above the stack of 30 earlier ones |
| 6 | Pretrained GPT-2 small reading rows as text (X-71) | 0.836872 alone, own stack +0.000126. A second column order gave another +0.00006 |
| 7 | Bayesian additive logit, one learned prior variance per reading of a column, plus found pairs (X-270) | 0.836818, one fit per fold, no bagging, CPU only |
| 8 | Ridge stack of 37 own models | 0.837714 |
| 9 | Ridge stack that adds about 350 openly licensed public single-model predictions | 0.837900 |

Four generative models with fixed weights (0.3, 0.3, 0.2, 0.2) scored 0.83891 on the public board, close to the full stack (0.83896). Most of the value sat in a few strong and different members.

## 3. Key techniques

### 3.1 Generative classifier for tables
- Turn a row into tokens. Put the class token first. Train an autoregressive model on p(tokens given class).
- Score: log prior odds + sum over tokens of [log p(token given Yes) - log p(token given No)].
- Why it helps (GUESS): it uses all columns as training targets, so it learns in another way than a discriminative model and errs elsewhere.
- Average several column orders, seeds and moving-average weights. One seed 0.835662, four seeds 0.836040.
- The per-token log ratios ("evidence") are a good diagnostic. As features for a second model they added nothing to our stack.

### 3.2 Tokens of numbers
- The class rate jumped at whole numbers. Integer and decimal tokens expose this. Gain 0.836040 to 0.837280.
- General lesson: plot the target rate against the finest value grid before choosing a representation. Look for steps, digits, rounding.

### 3.3 Pretrained GPT-2 on rows
- Text: class word, then column names and values, in one random order that stays fixed for the whole model.
- Training: 60 epochs on the 5000 original rows with shuffled columns, then 5 epochs on the competition rows.
- Models with different column orders make different errors. The mean of m orders followed A(1) + 0.000832 x (1 - 1/m), so returns fall quickly.
- We found no better order: where the strong columns stand did not matter measurably.
- A third order at weight 0.1 gave +0.000021 and +0.000009 on two folds of the own stack, and nothing on the stack that already held four GPT-2 readers.
- Shortening the text made training 2.5 times faster but kept only 12 percent of the gain.

### 3.4 Stacking
- Convert predictions to normal scores inside each fold. Fit a ridge logistic regression, nested over the folds.
- Penalty 0.0001 for 37 own models, 0.001 when hundreds of public ones are added.
- Without a sufficient penalty, absolute weights summed to 53 with large cancelling pairs, and the OOF looked better than it was.
- Health check: sum of absolute weights below 8, spread of the correction on test over OOF about 0.9.
- Check foreign OOF files for label leaks and other fold schemes. Cleaning moved a stack from 0.837943 to an honest 0.837831.

## 4. What did not work here (MEASURED)

| Idea | Result |
|---|---|
| More trees or small nets on the same encodings, more bagging | blends stay near 0.83697 |
| Explicit pairs in trees, deeper trees, random subspaces, factorization machine | no useful gain, or a loss |
| Trees refined with a pairwise AUC gradient | lowered the blend |
| Tokenized MLP without the additive start | overfits after 2 epochs |
| Trees, nets or logistic models on the evidence of the best generative model | up to 0.837305 alone, no gain in the stack |
| Soft labels on test rows | better single models, no better blend |
| Unlabelled rows in generative training | slightly worse |
| Training the small transformer on all rows instead of 80 percent | same public score |
| Class token at a random place | correlation 0.997 with the base model, no gain |
| Masked-column model instead of autoregressive | 0.793820 on fold 0 |
| GRU body, class-difference head, digit tokens | about zero or negative in the blend |
| Smoothing the evidence of single values | AUC falls, the "noise" was signal |
| Ranks, probabilities, logits or power means instead of normal scores | equal within about 0.00001 |
| Greedy ensemble selection | -0.000133 against ridge |
| Stack weights that depend on row groups | -0.000061 to -0.000622 |
| Trees on the residual of the finished stack | -0.00005 to -0.00008, 0 of 5 folds up |
| Mean of 24 stacks on random halves of members or rows | +0.000005 at best |
| Stack fitted on a smooth AUC | +0.000015 when half mixed with ridge, at the edge of noise |

## 5. Open directions (nobody has the answer yet)

| Direction | Reason | Rough cost | Uncertainty |
|---|---|---|---|
| Discriminative fine-tuning after generative training of GPT-2 | gave a small transformer +0.000887 alone | about 1 h more per T4 run | effect on the blend unknown, first test running |
| Pretrained models of other families (DistilGPT2, Pythia, SmolLM2, Qwen small) with the full text | other tokenizers and training data, other errors | 1.5 h on a T4 upwards per fold | never run with the full text |
| Larger pretrained models (GPT-2 medium and up) | more prior knowledge | A100 class GPU, about 4 h a fold (ESTIMATE) | never run |
| More GPT-2 column orders trained on all rows | repeatable gain | about 5 h on a T4 per order (ESTIMATE) | small and falling: about +0.00002 each |
| Large bags of very small transformers on CPU | free compute | about 11 h per fold on 4 cores | likely near zero |
| Other number representations in the text for pretrained models | tokens gave our largest jump | cheap to screen | the shortened text failed, so test the blend gain, not only speed |

Our view: a new *kind* of reader is more promising than another way to combine existing ones. This is a judgement, not a proof.

## 6. How to make better research decisions

1. **Ask what is scarce.** At first it was features, then diversity, at the end GPU hours. Move effort when the scarce thing changes.
2. **Scan the residuals of your best blend** before inventing features. If nothing is left there, stop feature work.
3. **Measure marginal value.** Mix the candidate at a fixed small weight (0.05, 0.1, 0.2) into the current best and look at the paired change on every fold.
4. **Write the decision rule before the run.** It prevents reading hope into noise.
5. **Screen cheaply, then confirm.** One fold and one network first. But test the real goal: a cheap recipe with a similar score alone may have almost no blend value. This mistake cost us about 10 GPU hours.
6. **Correlation is a fast filter.** Above 0.997 with an existing member a model added nothing.
7. **Use a law of averages to plan.** Fit gain against number of seeds, then estimate the value of the next GPU hour.
8. **Count your trials.** The best of twelve variants at +0.000015 is weak evidence, even if its interval excludes zero.
9. **Record failures with numbers.** The table in section 4 saved more time than any single success.
10. **Trust OOF over the public board** when folds are honest. Public differences of 0.00001 to 0.00002 were noise for us.

## 7. Traps

- Numbers from four folds are not comparable with five folds.
- Leaky foreign OOF files raise the OOF and not the real score.
- High public scores (here 0.8395 to 0.8462) likely come from rank blends fitted to the board (GUESS from public notebooks). One author of such a file expected a private loss of 0.0013 to 0.0022.
- bfloat16 in the output layer when scoring: about 0.002 AUC lost in a simulation, because the score is a small difference of large log probabilities. Score in float32.
- Correct likelihoods and no leak in a unit test do not exclude overfitting. Check a real fold.
- Hash or fingerprint model code and split, so that folds of different versions never mix.
- Time one real-size step before a long run. We lost 12 hours to a wrong estimate.
- Save optimizer and random states to outside storage about every 20 minutes. Free or cheap GPU sessions die without warning.
- Save the trained networks too, not only predictions. We did this late.

## 8. Limits of this report

- One data set, one split seed, one metric. No private score is known yet.
- Many screens used only fold 0 and one or two networks. A small true gain may have been missed.
- "Did not work" often means "added nothing to an already strong stack". The same idea may help a weaker baseline.
- Reference level: best honest OOF about 0.8379, best public score 0.83897.
