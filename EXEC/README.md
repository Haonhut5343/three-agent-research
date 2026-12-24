# EXEC: Claude's execution stream (`X-###`)

One loop: one hypothesis, one self-contained script, tests on synthetic data, one Kaggle run, one decision by a rule fixed before the run. State lives in this file.

| ID | Question | Status | Result |
|---|---|---|---|
| X-01 | Does an exact-value additive logit, corrected by trees, beat raw trees? | Completed | Primary INCONCLUSIVE. Target encoding PASS. Blend 0.836531, new reference |
| C-007 | Can a classifier tell train from test? | Completed | No, AUC 0.497 |
| X-02 | Pairs in the additive logit | Dropped, continued as X-09 | - |
| X-04 | Renewed five-member tree blend | Completed | REJECT, -0.000026 against B |
| X-05 to X-14 | One model family each, `models/` + `harness.py`, built into `kernels/` | Partly done | X-05, X-10, X-12 pass. X-06, X-07, X-08, X-09, X-11, X-13, X-14 do not |
| X-17, X-18 | LightGBM and CatBoost with target encodings, started from the additive logit | Completed | X-18 passes, X-17 does not |
| B5-* | The passing models bagged over 5 inner splits (`tools/build_kernel.py <name>:5`) | Completed | Each model +0.00015 to +0.00027, blend +0.000059 |
| X-19, X-20 | Students trained on true labels plus fold-strict soft labels of the test rows | Completed | X-20 passes alone, the blend gains nothing (V-07) |
| X-21 | Target encodings at several resolutions | Completed | Blend gains nothing (V-08) |
| X-22, X-23, X-24 | Value counts, digits, additive start on encodings, very shallow trees. X-23 is the control without counts | Completed | All pass. X-23 is the best single model, 0.836715. Counts do not help |
| X-25, X-26, X-27 | Second generation on the X-23 start: 4 leaves, CatBoost, linear leaves | Completed | All pass, V-10 blend 0.836966 |
| X-28 | Neural correction of the X-23 start, fed with encodings | Completed | Passes, most diverse member |
| X-30, X-31 | Generative classifier: class-conditional autoregressive transformer, without and with discriminative fine-tuning | Completed | Both pass. X-31 0.834890. First family to lift V-10 (V-13 0.837055) |
| X-34 | Order-agnostic generative classifier, 8 fixed orders | Completed | Passes, 0.835691, best generative model |
| X-44, X-45, X-46 | X-34 with fine-tuning; plus random orders (X-46); plus unlabelled rows (X-45) | Ready | - |
| X-50 | X-23 on top of the per-column evidence of X-46, second level | Waits for X-46 | - |
| X-43 | Masked pseudo-likelihood classifier (draft by D4) | Ready | - |
| X-42 | X-41 with a recurrent body (draft by D4) | Ready | - |
| X-37 | Attention network on encodings from the X-23 start (draft by D5) | Ready | - |
| X-41 | X-40 plus discriminative fine-tuning | Ready | - |
| X-36 | Averaged one-dependence estimators with a LightGBM correction (draft by D4) | Completed | Passes, 0.836132 |
| X-40 | Regularised generative classifier with 8 column orders, replaces X-34 | Completed | INCONCLUSIVE, 0.834777, no overfitting but closer to REF |
| X-38 | TabM with 32 members on encodings from the X-23 start (draft by D4) | Ready | - |
| X-39 | X-23 with a cyclic boosted additive start (draft by D5) | Completed | Passes, 0.836025, below X-23 |
| F10-* | The five best models trained on 90 instead of 80 percent of the rows (`tools/build_kernel.py <name>:5:2`) | Ready | - |
| X-32 | RealMLP-style network on exact-value and digit tokens (draft by D2) | Completed | REJECT, 0.834754, overfits after 2 epochs |
| X-33 | X-23 with hierarchical target encodings (draft by D3, rewritten) | Completed | Passes, 0.836522, below X-23 |
| X-34 | Order-agnostic generative classifier, 8 column orders (draft by D2) | Waits for X-30 and X-31 | - |
| X-35 | X-32 against overfitting, corrects the X-23 start | Completed | Passes, 0.836012 |
| Q-01, Q-02 | Which set of submissions gives the best chance of one high private score? `portfolio.py` | Ready | - |
| P-01, P-02 | Track P (D-022): bank of public single-model predictions and a nested stack, `public/` | Ready | - |
| X-16 | lgb_res with stronger ridge penalties | Completed | Better alone, worse in the blend |

Rule for every comparison: PASS needs delta AUC >= 0.0001, lower 95% > 0 and at least 4 of 5 folds up. REJECT when upper 95% < 0.0001. Otherwise INCONCLUSIVE, and the simpler model stays.

Tests: `python EXEC/X-01/test_x01.py`
