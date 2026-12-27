---
id: LANE-B
author: lane B
date: 2026-12-28
status: active
summary: Log of lane B, evidence of the readers and origin of the data. Newest line last. One line per step.
---
# Log of lane B

Format: time ICT | id | what runs or what came out, with numbers | what to do next, so that somebody else can go on

28 Dec 01:57 | B1 | Lane B starts (the owner gave this chat the letter B at 01:54). First B1/X-200: column weights for GPT-2 + X-63 evidence, nested over the folds, against fixed mixes. Then B2 (original 5000 rows) | next: read x67 to x69 results, write EXEC/models or a script kernel for X-200
28 Dec 01:59 | X-200, X-220 | Pushed as CPU kernels. x200-s6e12: nested column weights, squares, products and small trees on the evidence of X-63, X-64, GPT-2 against the fixed mix 0.3/0.3/0.4, files x200_<variant>_oof/test.csv. x220-s6e12: original table, residual scan of P-10 own (which groups of rows still carry information), traces of the generator | read with `python3 tools/job.py B collect x200-s6e12 x220-s6e12` from 02:10 on. x200: a variant with +0.0001 on fixed goes to the store, below +0.00003 closes B1. x220: groups with z above 5 become features or token changes, nothing above 5 means the stack is complete and only averaging is left
28 Dec 02:12 | X-220 | Done in 4.8 min. Rows are not copied: no exact repeats, values absent from the original 0 to 2 percent, id carries nothing (blocks, modulo, autocorrelation all below z 1), label of the nearest original rows adds nothing (residual z -1.6, 25 neighbours -0.9, distance 0.05). Original label by logistic model 10-fold AUC 0.778, boosting 0.772; these two applied to the competition rows 0.81922 and 0.81976, their residual signal is only the calibration of P-10. B3 is dead for id, copies, distance. The scan showed two flaws: P-10 own is not calibrated in the tails (score z 28), and pooled chi2 cancels between folds | X-221 repeats the scan calibrated and inside folds
28 Dec 02:12 | X-221 | x221-s6e12 pushed, about 10 min: residual scan for P-10 own, X-63, GPT-2, pairs, triples, digits, trees on top, neighbours of the same fold | collect from 02:25 on. Pairs or triples with z above 5 become features. All near 0: P-10 is complete, then only a better estimate (averaging, more readers) helps
28 Dec 02:20 | X-200, B1 closed | Fixed mix 0.837591. Nested: three weights 0.837589, column weights 0.837617 (+0.000025, 5 of 5 folds, lower95 -0.000001), squares 0.837588, products 0.837544, small trees 0.837612. Ridge always at the strongest value, so the column weights stay near one per reader. GPT-2 share: 0.3 0.837586, 0.35 0.837593, 0.4 0.837591, 0.5 0.837562. Best on P-10 own: +0.000013 at weight 0.3 | Below the bar of 0.00003, B1 stops, FAMILY no PASS. File of the column weights is in store/B.json. Do not refit weights when X-72 is complete, use fixed shares
