---
id: HANDOVER-HISTORY
author: Claude (lane A)
date: 2026-12-28
status: active
summary: What was tried since 22 December, first as a story, then one line per experiment. Search it before you start an idea.
---
# History

## The story

1. **22 to 23 Dec, baselines.** Trees on raw columns 0.8358 to 0.8360 (A-004), neural net on raw numbers 0.8333 (A-002). Audit of data, split and rules.
2. **24 Dec, encodings and start.** Nested target encodings help every tree library, an additive logit as the start of very shallow trees gives the best tree (X-23, 0.836715). First reference X-01 0.836531, 13 bagged models V-10 0.836966. More of the same stops there.
3. **24 to 25 Dec, first generative models.** X-30 alone only 0.834003, but the first model that lifts V-10. Random orders and averaging bring it to 0.835662 (X-46) and 0.836040 (X-55). Second-level models on their evidence reach 0.8368 to 0.8369.
4. **24 to 26 Dec, track P.** Bank of 419 public models, cleaned to 348. Stack 0.837831, public 0.83888. Since then this track grows only when our own models grow.
5. **26 Dec, tokens.** X-63 splits numbers into integer and decimal token: 0.837280, one model above the stack of 30 own models. X-64, a second bag, 0.837305. Own stack P-09 0.837528.
6. **26 to 27 Dec, pretrained reader.** GPT-2 (X-71) 0.836872 alone, largest gain in the family test (+0.000536). P-10: own 0.837654, with public models 0.837861, public score 0.83892.
7. **27 to 28 Dec, now.** Second GPT-2 order (X-72) folds 0.836938, 0.837255, (fold 2 runs), 0.837430, 0.836677. S-16, four generative models with fixed weights, equals the stack. Trainer ported to TPU, Colab queue, parallel lanes.

## Uploads

| ID | File | OOF | Public |
|---|---|---|---|
| S-01 | a004_test_B.csv | 0.836028 | CANCELLED |
| S-02 | x01_test_blend.csv | 0.836531 | 0.83803 |
| S-03 | combined_test.csv from V-02 batch 3 | 0.836802 | 0.83827 |
| S-04 | v10_test.csv | 0.836966 | 0.83838 |
| S-05 | v13ridge_test.csv from V-13 | 0.837055 | 0.83859 |
| S-06 | p02own_test.csv | 0.837095 | 0.83865 |
| S-07 | p04_0.003_test.csv | 0.837832 | 0.83888 |
| S-08 | p05_0.001_test.csv | 0.837943 | DROPPED |
| S-09 | p06_0.001_test.csv | 0.837831 | 0.83887 |
| S-10 | x63_gentf_split_test.csv | 0.83728 | 0.83864 |
| S-11 | p07_own_0.0001_test.csv | 0.837493 | 0.83881 |
| S-12 | p09_own_0.0001_test.csv | 0.837528 | 0.83882 |
| S-13 | x63_gentf_split_s5005_full_test.csv |  | 0.83864 |
| S-14 | p10_0.001_test.csv | 0.837861 | 0.83892 |
| S-15 | p10_own_0.0001_test.csv | 0.837654 | 0.83891 |
| S-16 | m3_generative_test.csv | 0.837811 | 0.83891 |

## One line per experiment

Columns: gain is the change in the family test (REF plus this model against REF 0.836531) or, for V and Q rows, the change of the blend. PASS from +0.0001. B5 means bagged five times, F10 means trained on 90 percent. Sources: `SHARED/results.json`, code in `EXEC/models/`.

| ID | What | OOF AUC | Gain | Reading |
|---|---|---|---|---|
| C-001 | Data and rules audit |  |   |  |
| P-001+Q0 | Three tree families, 5 folds, seed 42, plus ID and order checks |  |   |  |
| A-001 | Parallel CLI system test | logistic_full_train=0.831049; small_lgbm_full_train=0.834445 |   |  |
| A-003.cpu | Conditional-rank screen on X only, outer training fold 0 |  |   |  |
| A-004 | Leakage-controlled tree baseline B and token versus raw CatBoost | catboost_token=0.835481; catboost_raw=0.835765 | -0.000284 REJECT |  |
| A-002 | TabM-PLR on raw numbers, one seed, 5 folds | 0.833317 |   |  |
| A-005.base | E(N) = (3B + R(N))/4 against B | e_n=0.835865 | -0.000163 REJECT |  |
| X-01 | Exact-value additive logit, trees from it, and nested target encoding | lgb_raw=0.835823; glm=0.835372 | +0.000018 INCONCLUSIVE | The primary hypothesis is not confirmed: starting trees from the additive logit does not improve a single model. Nested target encoding does improve it. The three arms err differently enough that thei |
| C-007 | Train versus test discrimination | 0.497188 |   | No sign that random CV misrepresents test rows. |
| V-01 | X-01 blend against A-004 B, and where its gain comes from |  | +0.000503 PASS | Dropping lgb_res from the blend costs 0.000350. The additive start is what makes the arm useful. Replacing lgb_res by the plain additive model costs only 0.000056, so most of its value is the additive |
| X-05 | XGBoost depth 3 with nested target encoding | 0.836105 | +0.000125 PASS |  |
| X-06 | MLP with exact-value embeddings | 0.834428 | +0.000020 REJECT |  |
| X-07 | Logistic model on field and pair log-likelihood ratios | 0.835133 | +0.000075 INCONCLUSIVE |  |
| X-10 | CatBoost with nested target encoding | 0.836272 | +0.000145 PASS |  |
| X-12 | LightGBM with linear leaves on target encodings | 0.836260 | +0.000119 PASS |  |
| X-13 | Factorization machine | 0.832965 | -0.000243 REJECT |  |
| V-02 batch 1 | Equal rank mean of lgb_raw, lgb_te, lgb_res, X-05, X-10, X-12 | 0.836758 | +0.000227 PASS |  |
| X-08 | LightGBM refined with a pairwise AUC gradient | 0.835730 | -0.000074 REJECT | The refinement was kept in 3 of 5 folds and lowered the blend. |
| X-09 | lgb_te with selected pair encodings and feature_fraction 0.6 | 0.836228 | +0.000019 REJECT | Inner validation chose 0 pairs in all 5 folds, so pairs do not help. Its gain over lgb_te comes from the lower feature fraction. |
| X-14 | Six random-subspace models | 0.828883 | -0.000330 REJECT | Half of the columns is far too few. The signal is spread over many columns. |
| X-04 | Renewed five-member tree blend without target encoding | lgbm_shallow=0.835828; catboost_raw=0.835765 | -0.000026 REJECT | More tree settings on raw columns add nothing. Gains come from the representation. |
| X-11 | Depth 1 then depth 2 boosting | 0.836062 | +0.000028 REJECT |  |
| X-16 | lgb_res with C from 0.001 to 0.03 | 0.835993 | -0.000008 REJECT | C = 0.01 was chosen in all 5 folds and the model alone is better (0.835993 against 0.835841), yet it is worth less in the blend (V-04). |
| X-17 | LightGBM with target encodings from the additive logit | 0.836050 | +0.000061 REJECT | z = 4.11 but the gain is below 0.0001. Both ingredients in one model overlap with members already present. |
| X-18 | CatBoost with target encodings from the additive logit | 0.836078 | +0.000102 PASS | Passes narrowly. Not better alone than lgb_te, but different. |
| B5-X-10 | X-10 bagged over 5 inner splits | 0.836452 | +0.000174 PASS | 0.836272 to 0.836452. Best single member so far. |
| V-04 | X-16 in place of lgb_res in the X-01 blend |  | -0.000070 REJECT |  |
| V-02 batch 3 | Equal rank mean of 7 members, X-18 added | 0.836802 | +0.000271 PASS |  |
| B5-raw | raw bagged over 5 inner splits | 0.835971 | -0.000033 REJECT |  |
| B5-te | te bagged over 5 inner splits | 0.836350 | +0.000035 REJECT |  |
| B5-res | res bagged over 5 inner splits | 0.836040 | +0.000050 REJECT |  |
| B5-X-05 | X-05 bagged over 5 inner splits | 0.836366 | +0.000154 PASS |  |
| B5-X-12 | X-12 bagged over 5 inner splits | 0.836515 | +0.000151 PASS |  |
| B5-X-18 | X-18 bagged over 5 inner splits | 0.836261 | +0.000132 PASS |  |
| V-03 | Seven bagged models against the seven single ones, equal rank mean | auc_bagged=0.836861; auc_single=0.836802 | +0.000059 REJECT | Positive in 5 of 5 folds and lower95 > 0, but below the 0.0001 threshold, so REJECT under the fixed rule. Bagging lifts every single model by 0.00015 to 0.00027. Most of that gain is already in the bl |
| V-06 | Cross-fitted logistic stack of 17 single models against the equal blend of 7 | auc=0.836867; auc=0.836826 | +0.000064 REJECT | Learned weights add 0.000064, below the threshold. Equal weights stay. Blend, bagging and stack all end near 0.83686. This feature set is close to its ceiling. |
| X-20 | CatBoost student with soft labels on test rows | 0.836424 | +0.000137 PASS | Best single unbagged model so far (0.836424 against 0.836272 for X-10). |
| X-19 | LightGBM student with soft labels on test rows | 0.836349 | +0.000039 REJECT |  |
| V-07 | Seven bagged models plus X-19 and X-20 against the seven bagged models | auc_with=0.836855; auc_without=0.836861 | -0.000006 REJECT | Students improve single models but copy the blend they learned from, so the blend gains nothing. |
| X-21 | LightGBM on several resolutions of target encoding | 0.836203 | +0.000040 REJECT |  |
| V-08 | Seven bagged models plus X-21 against the seven bagged models | auc_with=0.83685; auc_without=0.836861 | -0.000011 REJECT |  |
| X-22 | Very shallow LightGBM from an additive logit on encodings, with counts and digits | 0.836665 | +0.000185 PASS | Adding value counts lowers the score slightly against X-23, so counts are not the useful part. |
| X-23 | X-22 without value counts | 0.836715 | +0.000195 PASS | Best single model by a wide margin: 0.836715 unbagged against 0.836515 for the best bagged one before. The gain comes from the additive start on nested encodings with digits and 4 pairs, plus 6-leaf t |
| X-24 | XGBoost depth 3 on the X-22 features | 0.836417 | +0.000151 PASS | Passes. Without the additive start it stays 0.0003 below X-23. |
| V-09 | Seven bagged models plus unbagged X-22 and X-24 against the seven bagged models | auc_with=0.836916; auc_without=0.836861 | +0.000055 REJECT | Below the 0.0001 threshold. Two unbagged newcomers in nine members have limited weight. Retested with bagged second-generation models in V-10. |
| X-25 | X-23 with 4 leaves and 12 encoded pairs | 0.836694 | +0.000209 PASS |  |
| X-26 | CatBoost depth 4 from the X-23 start | 0.836502 | +0.000207 PASS |  |
| X-27 | Linear-leaf LightGBM from the X-23 start | 0.836555 | +0.000204 PASS |  |
| B5-X-22 | X-22 bagged | 0.836822 | +0.000210 PASS |  |
| B5-X-23 | X-23 bagged. Best single model | 0.836829 | +0.000212 PASS |  |
| B5-X-24 | X-24 bagged | 0.836655 | +0.000173 PASS |  |
| B5-X-26 | X-26 bagged | 0.836591 | +0.000214 PASS |  |
| X-28 | Neural correction of the X-23 start, fed with encodings. First neural model that helps t | 0.835931 | +0.000197 PASS |  |
| B5-X-25 | X-25 bagged | 0.836802 | +0.000222 PASS |  |
| B5-X-27 | X-27 bagged | 0.836704 | +0.000223 PASS |  |
| B5-X-28 | X-28 bagged | 0.836031 | +0.000206 PASS |  |
| V-10 | 13 bagged models against the first 7, equal rank mean | 0.836966 | +0.000105 PASS | PASS. New reference. |
| V-11 | Cross-fitted logistic stack of the same 13 models against their equal blend | auc=0.836981; auc=0.836982 | +0.000015 REJECT | Learned weights add 0.000015. Equal weights stay. |
| X-32 | RealMLP-style network on exact-value and digit tokens | 0.834754 | +0.000009 REJECT | Overfits after 2 epochs. Tokens alone are not enough, X-35 adds the start and the encodings. |
| X-33 | X-23 with hierarchical target encodings | 0.836522 | +0.000205 PASS | Passes the family test but is 0.000192 below X-23. The hierarchy does not help the single model. |
| X-35 | Token network that corrects the X-23 start | 0.836012 | +0.000115 PASS | The start, the encodings and strong token decay remove the overfitting of X-32. |
| X-30 | Class-conditional autoregressive transformer, two column orders | 0.834003 | +0.000126 PASS | Weak alone but the most different member so far. Overfits from epoch 7 on, so X-40 regularises it. |
| B5-X-35 | X-35 over 5 inner splits | 0.836116 | +0.000130 PASS | Bagging adds 0.000104. |
| B5-X-33 | X-33 over 5 inner splits | 0.836693 | +0.000231 PASS | Passes alone, adds nothing to V-10 (V-14). |
| X-31 | Generative transformer with discriminative fine-tuning | 0.834890 | +0.000167 PASS | Fine-tuning adds 0.000887 alone and lifts the family test. |
| V-12 | V-10 plus X-30 twice and X-31 twice | 0.837034 | +0.000067 INCONCLUSIVE | INCONCLUSIVE. 0.837034, +0.000067 against V-10, 5 of 5 folds, lower95 +0.000020 |
| V-14 | V-10 plus B5-X-33 and B5-X-35 | 0.836968 | +0.000001 REJECT | REJECT. 0.836968, +0.000001. More models of the same kind add nothing |
| V-13 | Cross-fitted logistic stack of V-10, X-30 and X-31 | auc=0.837055; auc=0.837055 | +0.000089 INCONCLUSIVE | INCONCLUSIVE. 0.837055, +0.000089 against V-10, 5 of 5 folds, lower95 +0.000055. Best blend so far, just under the 0.0001 rule |
| X-39 | X-23 with a cyclic boosted additive start | 0.836025 | +0.000146 PASS | Below X-23 by 0.00069. The simple ridge start stays. |
| X-40 | Regularised generative transformer, 8 column orders | 0.834777 | +0.000079 INCONCLUSIVE | Regularisation removes the overfitting and adds 0.000774 alone, but less to the blend than X-30. |
| X-36 | Averaged one-dependence estimators with a LightGBM correction | 0.836132 | +0.000167 PASS | Passes. Generative side, cheap. |
| X-34 | Order-agnostic generative transformer, 8 fixed orders, averaged weights | 0.835691 | +0.000164 PASS | Family PASS +0.000164, OOF 0.835691, best generative model so far, stable over 20 epochs. X-40 was regularised too hard. 101 min |
| P-01 | Public bank of single-model predictions (track P) |  |   | 419 public single models accepted, 12 rejected. Best 0.837231. Licences CC0, CC BY 4.0, Apache 2.0 recorded |
| Q-01 | Portfolio of independent submissions | leader_auc=0.837055 |   | Independent files are too alike: paired sd only 0.00002 to 0.00004, chance of a private lead of 0.0001 over V-13 is practically zero. A better OOF is needed, not more variants of the same members |
| F10-X-28 | X-28 bagged with 90 percent training share | 0.836090 |   | The larger training share adds about 0.00006 per model. |
| F10-X-25 | X-25 bagged with 90 percent training share | 0.836864 |   | The larger training share adds about 0.00006 per model. |
| F10-X-23 | X-23 bagged, trained on 90 instead of 80 percent of the rows. Each official fold is scor | 0.836921 | +0.000246 PASS | OOF 0.836921, B5 version 0.836829 (+0.000092). Best own single model. 128 min |
| X-38 | TabM with 32 members on encodings, corrects the X-23 start | 0.836339 | +0.000213 PASS | Family PASS +0.000213, OOF 0.836339, best own neural model. 20 min |
| P-02 | Nested ridge stack of 19 own models (variant own) |  | +0.000129 PASS | First independent blend above the 0.0001 rule since V-10. New reference of the independent track. |
| X-42 | X-41 with a recurrent (GRU) body | 0.834026 | -0.000048 REJECT |  |
| B5-X-36 | X-36 over 5 inner splits | 0.836296 | +0.000183 PASS |  |
| X-46 | Generative transformer with a random column order in every batch, 32 scoring orders, fin | 0.835662 | +0.000178 PASS |  |
| F10-X-26 | X-26 bagged, trained on 90 instead of 80 percent of the rows. Each official fold is scor | 0.836732 | +0.000261 PASS |  |
| F10-X-27 | X-27 bagged, trained on 90 instead of 80 percent of the rows. Each official fold is scor | 0.836762 | +0.000251 PASS |  |
| P-03 | Nested ridge stack: 21 own, 419 public, all |  | +0.000182 PASS | own 0.837149 (+0.000182, PASS, best independent file). public 0.838098, all 0.838059. Public variants are NOT trusted yet: sum of absolute weights 53 with large cancelling pairs from one source, ridge |
| X-44 | X-34 plus discriminative fine-tuning | 0.835691 | +0.000164 PASS | Fine-tuned X-34 (0.835691). |
| X-50 | X-23 on top of the per-column evidence of X-44 (second level) | 0.836601 | +0.000238 PASS | X-23 plus evidence of X-44 (X-23 alone 0.836715). |
| X-51 | X-28 network with the per-column evidence of X-44 (second level) | 0.836547 | +0.000241 PASS | X-28 plus evidence of X-44 (X-28 alone 0.835931). |
| X-53 | Second-degree logistic model on the evidence of X-44 | 0.836494 | +0.000236 PASS | Second-degree logistic model on X-44 evidence. |
| P-04 | Leak and stability check of the public stack |  |   | Healthy at ridge 0.003: OOF 0.837832, weights sum 4.6, spread ratio of the correction 0.92 (own stack, proven on the public part, 0.82), gain on 5 of 5 folds and from many sources. The last 0.0003 at  |
| X-45 | X-46 plus unlabelled rows in the generative phase | 0.835439 | +0.000140 PASS | X-46 plus unlabelled rows (X-46 0.835662). |
| X-55 | Generative transformer: all rows, 4 seeds, random orders, two cards in parallel | 0.836040 | +0.000218 PASS | 4 seeds, all rows, random orders (X-46 with one seed 0.835662). |
| B5-X-56 | X-51 network with the evidence of X-55, 5 inner splits | 0.836782 | +0.000284 PASS | X-51 network with the evidence of X-55 (X-51 single 0.836547). |
| P-05 | Track P stack with 27 own models, plus a variant with a stronger ridge on the public col |  |   | Six more own models and stronger second-level networks add nothing to track P: ridge 0.003 0.837833 (P-04 0.837832), 0.001 0.837943 (0.837942). Own stack 0.837183 (P-03 0.837149). Shrinking the public |
| X-57 | X-55 with one body shared by both classes and a regularised class-difference head that s | 0.834347 | +0.000248 PASS | Weaker alone than X-55 (0.836040), so noise from two class passes is not what holds the generative models back; the class-difference head overfits. It is the most different strong input so far and add |
| B5-X-60 | X-56 with the evidence of X-55 and X-57 side by side | 0.836884 | +0.000318 PASS | X-56 network with the evidence of X-55 and X-57 side by side (X-56 0.836782 with X-55 alone). |
| P-06 | Track P stack on a cleaned public bank (no amanatar, no other folds), normal scores per  |  |   | Cleaned public bank (348 of 419 members: no amanatar, no subodhdahal, no 10-fold members). Honest level of track P: ridge 0.003 0.837752, 0.001 0.837831 (sum 7.0, ratio 0.90). The uncleaned bank gave  |
| X-63 | Generative transformer on integer and decimal tokens with four fixed column orders per n | 0.837280 | +0.000506 PASS | Splitting one-decimal numbers into an integer and a decimal token lifts the generative transformer from 0.836040 (X-55) to 0.837280. It is above the ridge stack of 30 own models (0.837228) and adds tw |
| P-07 | P-06 plus X-63, files of the own track too |  |   | X-63 lifts the own stack from 0.837228 to 0.837493 (ridge 0.0001, 31 models, 5 of 5 folds), the largest step of the own track. Track P does not move: 0.837833 against 0.837831 (P-06) at ridge 0.001, t |
| B5-X-69 | X-50 (X-23 trees plus evidence) on the evidence of X-63, 5 inner splits | 0.837305 | +0.000440 PASS | X-23 trees plus the 39 token evidence columns of X-63 (X-50 with the evidence of X-44 had 0.836601). |
| B5-X-67 | X-56 network with the 39 token evidence columns of X-63, 5 inner splits | 0.837305 | +0.000440 PASS | X-56 network with the 39 token evidence columns of X-63 (X-56 0.836782, X-60 0.836884). |
| X-68 | X-53 (second-degree logistic) on the evidence of X-63 | 0.837056 | +0.000419 PASS | Second-degree logistic model on the 39 token evidence columns of X-63 (X-53 0.836494). |
| X-64 | Second bag of X-63, other starts and other column orders | 0.837305 | +0.000512 PASS | Second bag of X-63 with other starts and column orders (X-63 0.837280). |
| P-08 | P-07 plus X-67, X-68, X-69 |  |   | Second-level models on X-63 in the stack: own 0.837494 (P-07 0.837496), track P 0.837833 (P-07 0.837833). |
| P-09 | P-08 plus X-64 |  |   | With X-64: own stack 0.837528 (P-08 0.837494, 5 of 5 folds up), ratio 0.89. Track P 0.837835, unchanged. |
| X-71 | GPT-2 small, pretrained, original data first, class first, one fixed column order. The r | 0.836872 | +0.000536 PASS | Joined from three runs, folds .836770 .837331 .836175 .837541 .836570. Alone below X-63, best family gain so far, correlation with X-63 0.993. Early check: weight 0.3 adds 0.00025 to X-63. |
| P-10 | P-09 plus X-71 (GPT-2, first order) |  |   | One GPT-2 order lifts the own stack by 0.000126 (0.837654) and track P by 0.000026 (0.837861). |
| X-601 | Greedy ensemble selection (Caruana) on the members of P-513-u6 | 0.837767 | -0.000133 on P-513-u6 | 0 of 5 folds up. Own models only -0.000029 on P-11 own |
| X-602 | Stack fitted on a smooth AUC | 0.837914 | +0.000015 on P-513-u6 | Half mix with P-513-u6, 4 of 5 folds up. S-39, public 0.83895 |
| X-603 | Family weights that change with the employee group | 0.837839 | -0.000061 on P-513-u6 | The weaker the penalty the worse, down to -0.000622 |
| X-604 | Shallow trees that start from the finished stack | 0.837846 | -0.000054 on P-513-u6 | 0 of 5 folds up |
| X-605 | Mean of the best file of every way of stacking | 0.837904 | +0.000004 on P-513-u6 | Correlation 0.999997 with it, the same file in practice. Ways of stacking are exhausted |
| X-606 | Mean of 24 stacks on random halves of members or rows | 0.837885 | -0.000015 on P-513-u6 | Own models only +0.000005 on P-11 own |

## Dropped or never run

| ID | Idea | Why |
|---|---|---|
| X-03-offsets |  | dropped.  |
| X-03 |  | dropped. Neural members keep failing (A-002, X-06). CU stay available for a better idea. |
| X-02 |  | dropped. lgb_res did not pass, so pairs move into target encoding. Continued as X-09. |
| X-41 | X-40 plus discriminative fine-tuning | dropped. Stopped on Colab after 3 folds (0.834796, 0.835208, 0.833594), no files kept. X-40 family is weaker than X-34, not repeated |
| X-37 | Attention network on the encodings, corrects the X-23 start | paused. D-028: GPU and CPU time goes to X-55 and the stack first |
| X-43 | Masked pseudo-likelihood classifier | paused. D-028: GPU and CPU time goes to X-55 and the stack first |
| X-52 | X-26 CatBoost with the per-column evidence of X-44 (second level) | paused. D-028: GPU and CPU time goes to X-55 and the stack first |
| X-54 | TabM with the evidence of X-44 (second level) | paused. D-028: GPU and CPU time goes to X-55 and the stack first |
| X-65 | Joint transformer on the tokens of X-63, class at a random place, mean of three chain-rule estimates | dropped. Folds 0.836912, 0.837533, 0.836253, 0.837726, 0.836966. Too close to X-63 (correlation 0.997): weight 0.05 adds 0.000003 to P-10 own, more weight lose |
| X-66 | Third bag of X-63, other starts and other column orders | paused. Another bag of X-63 adds less than a different model (X-71) |
| X-62 | Joint autoregressive transformer over the columns and the class, class at a random place, score = mean of thre | dropped. Replaced by X-65 on the better tokens |

Stack levels (ridge 0.0001 own, 0.001 with public models): P-06 0.837228 / 0.837831, P-07 0.837493 / 0.837833, P-08 0.837494 / 0.837833, P-09 0.837528 / 0.837835, P-10 0.837654 / 0.837861.
