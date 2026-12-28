"""X-363, EXEC/partial.py for the short GPT-2 texts X-360 to X-362. Base x71 = the same order with the long text, compare "new" with its auc. Early look at a model whose folds are only partly finished: what does it add to our best files on exactly these folds? CPU, no fitting.

Sources: kernels or data sets with <NAME>_s<seed>_fold<f>_bag0.npz (key pva) and with *_oof.csv files (id, fold, y, p_yes).
For fixed weights w: AUC((1-w) * base + w * new) - AUC(base), both as normal scores inside the fold. Nothing is tuned, so no fold sees its own labels.
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as auc

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"
NEW, BASES, WEIGHTS = ["x361_", "x364_", "x365_", "x450_", "x451_", "x452_"], ["x71_gpt2_fixed_order", "x63_gentf_split", "p10_own_0.0001", "p11_own_0.0001"], [0.05, 0.1, 0.2, 0.3, 0.5]


def z(p):
    return norm.ppf((rankdata(p) - 0.5) / len(p))


def one(pattern):
    hits = sorted(glob.glob(f"{ROOT}/**/{pattern}", recursive=True))
    assert hits, pattern
    return hits[0]


base = {b: pd.read_csv(one(b + "_oof.csv")).sort_values("id").reset_index(drop=True) for b in BASES}
first = base[BASES[0]]
for b in BASES:
    assert (base[b].id == first.id).all() and (base[b].fold == first.fold).all() and (base[b].y == first.y).all(), b
new = {}
for h in sorted(q for n in NEW for q in glob.glob(f"{ROOT}/**/{n}*_s*_fold*_bag0.npz", recursive=True)):
    seed, f = os.path.basename(h).split("_fold")[0], int(h.split("_fold")[-1].split("_")[0])
    new.setdefault(seed, {})[f] = np.load(h)["pva"]
res = dict(experiment="partial " + " ".join(NEW), submitted=False, seeds={})
for seed, folds in new.items():
    rows = []
    for f, p in sorted(folds.items()):
        i = np.flatnonzero(first.fold.to_numpy() == f); y = first.y.to_numpy()[i]
        assert len(p) == len(i) and np.isfinite(p).all(), (seed, f)
        q = z(p); row = dict(fold=f, new=round(auc(y, q), 6))
        for b in BASES:
            s = z(base[b].p_yes.to_numpy()[i]); a = auc(y, s)
            row[b] = dict(auc=round(a, 6), corr=round(float(np.corrcoef(s, q)[0, 1]), 4), gain={str(w): round(auc(y, (1 - w) * s + w * q) - a, 6) for w in WEIGHTS})
        rows.append(row); print(json.dumps(row), flush=True)
    res["seeds"][seed] = dict(folds=rows, mean_gain={b: {str(w): round(float(np.mean([r[b]["gain"][str(w)] for r in rows])), 6) for w in WEIGHTS} for b in BASES})
os.makedirs(OUT, exist_ok=True)
json.dump(res, open(f"{OUT}/partial_result.json", "w"), indent=1)
print("MODEL_RESULT=" + json.dumps(res), flush=True)
