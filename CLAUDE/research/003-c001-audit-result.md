---
id: C-R003
author: Muse, translated by Claude
date: 2026-12-21
status: active
summary: C-001 confirms the data facts and official limits in the brief. It does not confirm the V0-V8 history or the Top 5% threshold.
---

# C-001 result: the brief matches the real data

Run on a Kaggle machine with the owner's approval. Private notebook `notebookec98058d4b`, CPU, internet off, audit cell 10.2 seconds, no training, no submission. Full JSON: [audit-output.json](../experiments/C-001/audit-output.json).

| Claim | Check | Result |
|---|---|---|
| Train 699689 rows | 699689 x 29 columns | Match |
| Test 299867 rows | 299867 x 28 columns | Match |
| 27 features besides ID and target | 29 columns = id + 27 + attrition. Test equals train without target | Match |
| Positive rate about 17.79% | Yes 124487 / 699689 = 17.7918% | Match |
| No missing data | 0 missing cells in train and test | Match |
| Deadline 31 Dec 2026 23:59 UTC | Overview page: Final Submission Deadline December 31, 2026, all deadlines 11:59 PM UTC | Match |
| 5 submissions per day, 2 final picks | Rules page, Submission Limits | Match |
| External data needs a rules check | Rules page: external data, tools and pretrained models allowed under reasonable conditions, within the spirit of the competition | Clear |
| Internet in notebooks | No specific rule found on Overview or Rules. C-001 ran with internet off | No explicit rule found |

More evidence: no duplicate IDs within train or test, none shared between them. Categorical columns have no unseen test values. Few numeric test values are unseen in train (at most 293 rows, monthly_income). Whole-number shares match the history where measured: years_at_company 23.56%, years_since_promotion 18.50%, burnout_score 14.19%, last_review_score 16.92%. total_working_years has 285 distinct values, outside this audit's staircase scan, so its historical share of 49.28% is not confirmed.

The Kaggle account had accepted the competition rules before.

**Not confirmed:** the V0-V8 history, the current Top 5% threshold, and the present position of the historical 0.83889. Keep internet off when packaging a submission notebook.
