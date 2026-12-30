"""X-550: files with a new GPT-2 order that has only some of its five folds. CPU, 3 minutes, nothing is fitted, all weights are fixed before the run.

N = mean of the finished folds of one order (x431, normal scores). A fold model has seen 80 percent of the rows, so its test scores are as good as those of any other fold.
Own files:    own_a = 0.9 P-11 own + 0.1 N, own_b = 0.76 P-11 own + 0.08 each of X-71, X-72 and N.
Public files: pub_a = 0.9 P-513-u6 + 0.1 N, pub_b = 0.76 P-513-u6 + 0.08 each of X-71, X-72 and N (S-22 was 0.8 + 0.1 + 0.1), pub_c = 0.9 S-22 + 0.1 N.
Gain = AUC against the base on the finished folds only. A file is used only when its mean gain on the base is above 0.
"""
import glob, hashlib, json, os, re, sys
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"; OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"
z = lambda p: ndtri((rankdata(p) - 0.5) / len(p))


def auc(y, s):
    r = rankdata(s); m = y.sum(); return float((r[y == 1].sum() - m * (m + 1) / 2) / (m * (len(y) - m)))


def one(n):
    h = sorted(glob.glob(f"{ROOT}/**/{n}", recursive=True)); assert h, n; return h[0]


BASE = dict(own="p11_own_0.0001", u6="p513_u6", x71="x71_gpt2_fixed_order", x72="x71_gpt2_fixed_order_s2002")
O = {k: pd.read_csv(one(v + "_oof.csv")).sort_values("id") for k, v in BASE.items()}; T = {k: pd.read_csv(one(v + "_test.csv")).sort_values("id") for k, v in BASE.items()}
d = O["own"]; ids, fold, y = d.id.to_numpy(), d.fold.to_numpy(), d.y.to_numpy(); tids = T["own"].id.to_numpy()
assert all((q.id.to_numpy() == ids).all() and (q.fold.to_numpy() == fold).all() for q in O.values()) and all((q.id.to_numpy() == tids).all() for q in T.values())
new = {int(re.search(r"_fold(\d)_", h)[1]): np.load(h) for h in glob.glob(f"{ROOT}/**/x431_*_fold*_bag0.npz", recursive=True)}; F = sorted(new); assert F
assert len({re.search(r"_s(\d+)_fold", h)[1] for h in glob.glob(f"{ROOT}/**/x431_*_fold*_bag0.npz", recursive=True)}) == 1, "one order only"
to = {k: z(q.attrition.to_numpy()) for k, q in T.items()}; to["N"] = z(np.mean([z(new[f]["pte"]) for f in F], 0)); assert len(to["N"]) == len(tids)
WAYS = dict(own_a=dict(own=0.9, N=0.1), own_b=dict(own=0.76, x71=0.08, x72=0.08, N=0.08), pub_a=dict(u6=0.9, N=0.1), pub_b=dict(u6=0.76, x71=0.08, x72=0.08, N=0.08), pub_c=dict(u6=0.72, x71=0.09, x72=0.09, N=0.1),
            s19=dict(own=1.0), s22=dict(u6=0.8, x71=0.1, x72=0.1), u6=dict(u6=1.0), own_71_72=dict(own=0.8, x71=0.1, x72=0.1))
S, A = {}, {k: [] for k in WAYS}
for f in F:
    i = np.flatnonzero(fold == f); v = {k: z(q.p_yes.to_numpy()[i]) for k, q in O.items()}; v["N"] = z(new[f]["pva"]); assert len(v["N"]) == len(i)
    A.setdefault("N", []).append(auc(y[i], v["N"]))
    for k, w in WAYS.items():
        A[k].append(auc(y[i], sum(a * v[q] for q, a in w.items())))
te = {k: sum(a * to[q] for q, a in w.items()) for k, w in WAYS.items()}; res = dict(experiment="X-550", submitted=False, folds=F, auc={k: [round(a, 6) for a in v] for k, v in A.items()}, files=[])
for k in WAYS:
    if k[:4] not in ("own_", "pub_") or k == "own_71_72":
        continue
    b = "s19" if k.startswith("own") else "u6"; g = [round(p - q, 6) for p, q in zip(A[k], A[b])]; t = te[k] / te[k].std()
    n = f"p550_{k}_{len(F)}f_test.csv"; pd.DataFrame(dict(id=tids, attrition=ndtr(t))).to_csv(f"{OUT}/{n}", index=False)
    res["files"].append(dict(file=n, base=b, gain=g, mean_gain=round(float(np.mean(g)), 6), use=bool(np.mean(g) > 0), gain_on_s22=[round(p - q, 6) for p, q in zip(A[k], A["s22"])], corr_s19=round(float(np.corrcoef(rankdata(te[k]), rankdata(te["s19"]))[0, 1]), 6),
                             corr_s22=round(float(np.corrcoef(rankdata(te[k]), rankdata(te["s22"]))[0, 1]), 6), sha256=hashlib.sha256(open(f"{OUT}/{n}", "rb").read()).hexdigest()))
json.dump(res, open(f"{OUT}/x550_result.json", "w"), indent=1); print("MODEL_RESULT=" + json.dumps(res), flush=True)
