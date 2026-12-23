# C-001: verify the S6E12 brief on a Kaggle machine

- Author: Muse, translated by Claude. Status: completed 2026-12-21.
- Hypothesis: the data facts in the brief (train 699689 rows, test 299867 rows, 27 features besides ID and target, about 17.79% positive, nothing missing) match the real Kaggle data. This is a verification, not a model experiment.
- Data: competition `playground-series-s6e12` attached to the notebook. Data stays on Kaggle.
- Run: `audit.py`, CPU, no training, no submission. Kaggle Notebook in the browser (no CLI access then). The owner approved temporary use of Kaggle machines on 2026-12-21.
- Limit: one audit run of a few CPU minutes.
- Success criteria, fixed before the run: print JSON with train/test shape, columns and dtypes, target distribution, missing cells, duplicate IDs, test values unseen in train, one-decimal staircase columns and environment. Compare each number with the brief and record match or mismatch in `result.json`.
- Out of scope: V9, repeating the known exact-token pilot, treating V0-V8 numbers as results of this repo.
