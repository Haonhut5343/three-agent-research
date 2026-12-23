# P-001 + Q0: build an S6E12 portfolio on Kaggle

- Author: Muse, translated by Claude. Status: completed 2026-12-22, exploratory.
- Hypothesis: a rank blend of three strong families (CatBoost exact token, shallow LightGBM on original features, HistGradientBoosting one-hot exact value) reaches OOF near the reported community ceiling. Q0 checks ID/row-order signal, near duplicates between train and test, and the seed-averaging curve.
- Data: competition `playground-series-s6e12` attached to the notebook. Data stays on Kaggle.
- Run: `train.py`, 5 stratified folds, seed 42, GPU if available, no submission. The owner approved the Kaggle run on 22/12/2026.
- Criteria: report OOF per family and rank blend with fold AUC, full Q0, environment and run time in `result.json`. Path B reference: OOF at least 0.8366 and 90% lower bound above 0.8355. Not called nested, because selection was not inside a nested loop.
- Note: `hgb_onehot` became ordinal coding in the final version.
