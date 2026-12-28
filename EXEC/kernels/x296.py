"""X-296 (lane B, free pool): two last cheap questions about the four generative files. CPU, no fit on scored rows, no upload.
average     normal scores (reference, 0.3 X-63 + 0.3 X-64 + 0.2 X-71 + 0.2 X-72), logits, probabilities, ranks, power means of the odds. All with the same weights.
neighbours  are the residuals of nearest rows alike in the evidence space (columns of X-63 and X-64, columns of X-71 and X-72, both)? Only rows of the same fold are compared,
            so no label has been seen by the model that scores it. z near 0 = nothing for a neighbour model to learn. X-221 did this for raw columns."""
import glob, json, sys, time
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"
F = dict(a="x63_gentf_split", b="x63_gentf_split_s2002", g="x71_gpt2_fixed_order", h="x71_gpt2_fixed_order_s2002"); W = dict(a=0.3, b=0.3, g=0.2, h=0.2); T0 = time.time()


def one(p):
    h = sorted(glob.glob(f"{ROOT}/**/{p}", recursive=True)); assert h, p
    return h[0]


def placements(y, s):
    pos, neg = s[y == 1], s[y == 0]; m, n = len(pos), len(neg); r = rankdata(np.r_[pos, neg])
    return (r[:m] - rankdata(pos)) / n, 1 - (r[m:] - rankdata(neg)) / m


def auc(y, s):
    return float(placements(y, s)[0].mean())


def compare(y, fold, a, b):
    (pa, na), (pb, nb) = placements(y, a), placements(y, b); d = float(pa.mean() - pb.mean())
    se = float(np.sqrt(np.var(pa - pb, ddof=1) / len(pa) + np.var(na - nb, ddof=1) / len(na)))
    fd = [round(auc(y[fold == f], a[fold == f]) - auc(y[fold == f], b[fold == f]), 6) for f in range(5)]; up = sum(x > 0 for x in fd)
    return dict(delta=round(d, 6), lower95=round(d - 1.96 * se, 6), upper95=round(d + 1.96 * se, 6), folds=fd, up=up, verdict="PASS" if d >= 1e-4 and d - 1.96 * se > 0 and up >= 4 else "no")


def z(p):
    return norm.ppf((rankdata(p) - 0.5) / len(p))


def foldz(p, fold):
    o = np.empty(len(p))
    for f in range(5):
        o[fold == f] = z(p[fold == f])
    return o


first = pd.read_csv(one(F["a"] + "_oof.csv")); y, fold, ids = first.y.to_numpy(), first.fold.to_numpy(), first.id.to_numpy()
P = {k: np.clip(pd.read_csv(one(v + "_oof.csv")).set_index("id").loc[ids].p_yes.to_numpy(), 1e-9, 1 - 1e-9) for k, v in F.items()}; L = {k: np.log(p / (1 - p)) for k, p in P.items()}; mean = lambda D: sum(W[k] * D[k] for k in W)
S = dict(normal=mean({k: foldz(p, fold) for k, p in P.items()}), logit=mean(L), probability=mean(P), rank=mean({k: norm.cdf(foldz(p, fold)) for k, p in P.items()}))
for q in (-1.0, -0.3, 0.3, 1.0):
    S[f"odds power {q:g}"] = np.log(mean({k: np.exp(q * l) for k, l in L.items()})) / q
res = dict(experiment="X-296", submitted=False, average={k: dict(auc=round(auc(y, s), 6), **compare(y, fold, s, S["normal"])) for k, s in S.items()}); print(json.dumps(res["average"]), flush=True)
s, eta = S["normal"], np.empty(len(y))
for f in range(5):
    t = fold != f; sp = SplineTransformer(n_knots=12, degree=3, knots="quantile").fit(s[t][:, None]); m = LogisticRegression(C=100, max_iter=500).fit(sp.transform(s[t][:, None]), y[t]); eta[~t] = m.decision_function(sp.transform(s[~t][:, None]))
p = 1 / (1 + np.exp(-eta)); r, v = y - p, p * (1 - p)
for f in range(5):
    r[fold == f] -= v[fold == f] * r[fold == f].sum() / v[fold == f].sum()
E = {k: np.load(one(n + "_fields.npz"))["oof"].astype(np.float32) for k, n in F.items()}; A, B = 0.5 * (E["a"] + E["b"]), 0.5 * (E["g"] + E["h"]); res["neighbours"] = {}
for tag, X in dict(small_transformers=A, gpt2=B, both=np.hstack([A, B])).items():
    num, den = {k: 0.0 for k in (1, 5, 20, 100)}, {k: 0.0 for k in (1, 5, 20, 100)}
    for f in range(5):
        i = np.flatnonzero(fold == f); Q = X[i]; sq = (Q ** 2).sum(1); qs = np.random.RandomState(f).choice(len(i), min(12000, len(i) // 2), replace=False)
        for u in range(0, len(qs), 1000):
            j = qs[u:u + 1000]; D = sq[None] - 2 * Q[j] @ Q.T; D[np.arange(len(j)), j] = np.inf; top = np.argpartition(D, 100, 1)[:, :100]; top = np.take_along_axis(top, np.take_along_axis(D, top, 1).argsort(1), 1)
            for k in num:
                num[k] += float((r[i[j]][:, None] * r[i[top[:, :k]]]).sum()); den[k] += float((v[i[j]][:, None] * v[i[top[:, :k]]]).sum())
    res["neighbours"][tag] = {str(k): round(num[k] / den[k] ** 0.5, 2) for k in num}; print(tag, res["neighbours"][tag], round(time.time() - T0), flush=True)
json.dump(res, open(f"{OUT}/x296_result.json", "w"), indent=1); print("DONE", flush=True)
