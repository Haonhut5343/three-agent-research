"""X-320: which way of writing the numbers carries the most class signal? CPU screen for the token ideas of lane C (C3), no transformer.

An additive ridge logit on one-hot tokens is fitted for every way of writing. The data are close to additive, so a split that helps here gives the
generative model better evidence too. Only the training rows of outer fold 0 are used: 80 percent fit, 20 percent score. Outer fold 0 is never read.
Base: the tokens of X-63 (one decimal -> whole part and decimal digit, long numbers -> three leading digits and the rest). First ways that change all
columns of a kind, then the best alternatives column by column.
"""
import glob, json, os, sys, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

T0 = time.time(); FAST = len(sys.argv) > 1
D = sys.argv[1] if FAST else os.path.dirname(glob.glob("/kaggle/input/**/playground-series-s6e12/train.csv", recursive=True)[0])
d = pd.read_csv(f"{D}/train.csv"); y = (d.attrition == "Yes").to_numpy(int)
tr, _ = next(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)); d, y = d.iloc[tr].reset_index(drop=True), y[tr]
a, b = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=320).split(y, y))
cols = [c for c in d.columns if c not in ("id", "attrition")]
kind = {}
for c in cols:
    v = d[c]
    if not pd.api.types.is_numeric_dtype(v) or pd.api.types.is_bool_dtype(v):
        kind[c] = "cat"
    else:
        v = v.to_numpy(float); kind[c] = "dec" if np.any(np.abs(v - np.round(v)) > 1e-6) else "long" if d[c].nunique() > 1000 else "int"
X = {c: pd.factorize(d[c].astype(str), sort=True)[0] if kind[c] == "cat" else np.round(d[c].to_numpy(float) * (10 if kind[c] == "dec" else 1)).astype(np.int64) for c in cols}
for c in cols:
    if kind[c] != "cat":
        q = X[c]; print("COLUMN", c, kind[c], "levels", len(np.unique(q)), "min", q.min(), "max", q.max(), "share whole" if kind[c] == "dec" else "share of tens", round(float((q % 10 == 0).mean()), 3), flush=True)


def lead(v, k):
    ten = 10 ** np.maximum(np.floor(np.log10(np.maximum(v, 1))).astype(np.int64) - (k - 1), 0)
    return v // ten + 10000 * ten, v % ten + 10000 * ten


def bins(v, n):
    return np.searchsorted(np.unique(np.quantile(v[a], np.arange(1, n) / n)), v, side="right")


DEC = dict(exact=lambda v: [v], whole=lambda v: [v // 10], split=lambda v: [v // 10, v % 10], split_exact=lambda v: [v // 10, v % 10, v], nearest=lambda v: [(v + 5) // 10, v % 10],
           flag=lambda v: [v // 10, (v % 10 == 0) * 1], split_flagwhole=lambda v: [v // 10, v % 10, np.where(v % 10 == 0, v // 10, -1)], half=lambda v: [v // 10, v % 10, v // 5],
           two_whole=lambda v: [v // 10, v % 10, v // 20], five_whole=lambda v: [v // 10, v % 10, v // 50], tens_ones=lambda v: [v // 100, v // 10 % 10, v % 10], shifted=lambda v: [v // 10, v % 10, (v + 5) // 10])
LONG = dict(lead3=lambda v: list(lead(v, 3)), lead2=lambda v: list(lead(v, 2)), lead2_3=lambda v: [lead(v, 2)[0], *lead(v, 3)], lead1_2_3=lambda v: [lead(v, 1)[0], lead(v, 2)[0], *lead(v, 3)], bins50=lambda v: [bins(v, 50)],
            bins200=lambda v: [bins(v, 200)], lead3_bins20=lambda v: [*lead(v, 3), bins(v, 20)], lead3_bins100=lambda v: [*lead(v, 3), bins(v, 100)], thousand=lambda v: [v // 1000, v % 1000 // 100, v % 100], lead3_last=lambda v: [*lead(v, 3), v % 10, v % 100],
            lead3_exact=lambda v: [*lead(v, 3), v], lead3_only=lambda v: [lead(v, 3)[0]])
INT = dict(plain=lambda v: [v], tens_ones=lambda v: [v // 10, v % 10], plain_ones=lambda v: [v, v % 10], plain_fives=lambda v: [v, v // 5], plain_tens=lambda v: [v, v // 10], plain_bins5=lambda v: [v, bins(v, 5)])
BASE = dict(dec="split", long="lead3", int="plain")
WAYS = dict(dec=DEC, long=LONG, int=INT)
cache = {}


def block(c, way):
    if (c, way) not in cache:
        out = []
        for p in ([X[c]] if kind[c] == "cat" else WAYS[kind[c]][way](X[c])):
            lv, i = np.unique(p, return_inverse=True); out.append(sp.csr_matrix((np.ones(len(i), np.float32), (np.arange(len(i)), i)), shape=(len(i), len(lv))))
        cache[(c, way)] = sp.hstack(out, format="csr")
    return cache[(c, way)]


def score(ways, C=0.02):
    M = sp.hstack([block(c, ways.get(c)) for c in cols], format="csr")
    p = LogisticRegression(C=C, solver="lbfgs", max_iter=30 if FAST else 300, tol=1e-5).fit(M[a], y[a]).decision_function(M[b])
    w = y[b] == 1; from scipy.stats import rankdata
    r = rankdata(p); ll = float(np.mean(np.logaddexp(0, np.where(w, -p, p))))
    return roc_auc_score(y[b], p), ll, M.shape[1]


base = {c: BASE.get(kind[c]) for c in cols}
res = dict(experiment="x320", rows_fit=len(a), rows_score=len(b), kinds=kind, ridge=[], kind_ways=[], column_ways=[])
for C in (0.002, 0.005, 0.01, 0.02, 0.05, 0.2):
    s = score(base, C); res["ridge"].append(dict(C=C, auc=round(s[0], 6), logloss=round(s[1], 6))); print("RIDGE", res["ridge"][-1], round((time.time() - T0) / 60, 1), "min", flush=True)
C = max(res["ridge"], key=lambda r: -r["logloss"])["C"]; ref = score(base, C); res["base"] = dict(C=C, auc=ref[0], logloss=ref[1], levels=ref[2])
for k in ("dec", "long", "int"):
    for w in WAYS[k]:
        if w != BASE[k] and any(kind[c] == k for c in cols):
            s = score({**base, **{c: w for c in cols if kind[c] == k}}, C); r = dict(kind=k, way=w, auc_gain=round(s[0] - ref[0], 6), logloss_gain=round(ref[1] - s[1], 7), levels=s[2]); res["kind_ways"].append(r); print("KIND", r, flush=True)
json.dump(res, open("x320_result.json", "w"), indent=1)
few = dict(dec=["exact", "split_flagwhole", "half", "two_whole", "split_exact"], long=["lead2_3", "lead3_bins20", "lead3_exact"], int=["plain_ones", "plain_fives", "plain_bins5"])
for c in cols:
    for w in few.get(kind[c], []):
        if time.time() - T0 < 5 * 3600:
            s = score({**base, c: w}, C); r = dict(column=c, way=w, auc_gain=round(s[0] - ref[0], 6), logloss_gain=round(ref[1] - s[1], 7)); res["column_ways"].append(r); print("COL", r, flush=True)
    json.dump(res, open("x320_result.json", "w"), indent=1)
print("DONE", round((time.time() - T0) / 60, 1), "min", flush=True)
