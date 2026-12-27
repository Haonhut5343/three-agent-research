"""X-221 (lane B): residual scan of X-220 done right. CPU, aggregates only.

Two corrections. (1) P-10 own is a sum of normal scores and not calibrated in the tails, so a spline of the score is fitted on the other folds first.
(2) Out-of-fold predictions of row i learned from the labels of the other folds, so residual sums of one group cancel between folds and hide noise and signal.
Here every chi2 is computed inside a fold and summed over the folds. z near 0 = nothing left. z above 0 = missing structure or estimation noise.
`pooled` is the same statistic over all folds together: the part that is alike in all folds minus the cancellation.
Extra: does a small tree model on raw columns and digits improve the calibrated score, and are residuals of nearest rows of the same fold alike?
"""
import glob, itertools, json, os, sys, time
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"
T0 = time.time(); RES = dict(experiment="X-221", submitted=False, models={})
MODELS = dict(p10="p10_own_0.0001", x63="x63_gentf_split", gpt2="x71_gpt2_fixed_order")


def one(p):
    h = sorted(glob.glob(f"{ROOT}/**/{p}", recursive=True)); assert h, p
    return h[0]


def auc(y, s):
    r = rankdata(s); m = y.sum(); return float((r[y == 1].sum() - m * (m + 1) / 2) / m / (len(y) - m))


comp = os.path.dirname(one("playground-series-s6e12/train.csv")); tr = pd.read_csv(comp + "/train.csv")
feats = [c for c in tr.columns if c not in ("id", "attrition")]; A, num = {}, []
for c in feats:
    if pd.api.types.is_numeric_dtype(tr[c]) and not pd.api.types.is_bool_dtype(tr[c]):
        num.append(c); A[c] = np.round(tr[c].to_numpy(float) * 10).astype(np.int64)
    else:
        A[c] = pd.factorize(tr[c].astype(str), sort=True)[0].astype(np.int64)
G = {}
for c in feats:
    if c in num and (A[c] % 10).any():
        G["int " + c], G["dec " + c] = A[c] // 10, A[c] % 10
    elif c in num and len(np.unique(A[c])) > 1000:
        G["int " + c], G["mod10 " + c], G["mod100 " + c] = A[c] // 5000, A[c] // 10 % 10, A[c] // 10 % 100
    else:
        G["int " + c] = A[c]


def cut(x, k):
    u = np.unique(x); return np.searchsorted(u, x) if len(u) <= k else np.searchsorted(np.unique(np.quantile(x, np.linspace(0, 1, k + 1)[1:-1])), x, side="right")


def scan(g, r, v, fold, df_lost=0):
    u, g = np.unique(g, return_inverse=True); k = len(u); h = g + k * fold
    a, b = np.bincount(h, r, 5 * k), np.bincount(h, v, 5 * k); ok = b > 3; c, d = (a[ok] ** 2 / b[ok]).sum(), ok.sum()
    pa, pb = np.bincount(g, r, k), np.bincount(g, v, k); o = pb > 3; pc, pd_ = (pa[o] ** 2 / pb[o]).sum(), o.sum()
    return dict(z=round(float((c - d) / max(2 * d, 1) ** 0.5), 2), pooled=round(float((pc - pd_) / max(2 * pd_, 1) ** 0.5), 2), df=int(d), gain=round(float(c - d) / 2, 1))


def table(P, n=15):
    z, q = np.array([p["z"] for p in P.values()]), np.array([p["pooled"] for p in P.values()])
    return dict(count=len(z), mean_z=round(float(z.mean()), 3), sd_z=round(float(z.std()), 3), mean_pooled=round(float(q.mean()), 3), sd_pooled=round(float(q.std()), 3), mean_gain=round(float(np.mean([p["gain"] for p in P.values()])), 2),
                top=dict(sorted(P.items(), key=lambda t: -t[1]["z"])[:n]), top_pooled=dict(sorted(P.items(), key=lambda t: -t[1]["pooled"])[:n]))


p20, p6 = {c: cut(A[c], 20) for c in feats}, {c: cut(A[c], 6) for c in feats}
for name, f0 in MODELS.items():
    d = pd.read_csv(one(f0 + "_oof.csv")).set_index("id").loc[tr.id]; y, fold = d.y.to_numpy(), d.fold.to_numpy(); s = np.empty(len(y)); eta = np.empty(len(y))
    for f in range(5):
        s[fold == f] = norm.ppf((rankdata(d.p_yes.to_numpy()[fold == f]) - 0.5) / (fold == f).sum())
    for f in range(5):  # calibration learned on the other folds
        t = fold != f; sp = SplineTransformer(n_knots=12, degree=3, knots="quantile").fit(s[t][:, None]); m = LogisticRegression(C=100, max_iter=500).fit(sp.transform(s[t][:, None]), y[t]); eta[~t] = m.decision_function(sp.transform(s[~t][:, None]))
    p = 1 / (1 + np.exp(-eta)); r, v = y - p, p * (1 - p)
    for f in range(5):  # the class rate of a fold is fixed by the split
        r[fold == f] -= v[fold == f] * r[fold == f].sum() / v[fold == f].sum()
    M = dict(auc=round(auc(y, s), 6), logloss_calibrated=round(float(np.mean(np.logaddexp(0, eta) - y * eta)), 6), score=scan(cut(s, 100), r, v, fold)); q = lambda P: {k: scan(g, r, v, fold) for k, g in P.items()}
    M["single"] = table(q({**G, **{"exact " + c: A[c] for c in num}}), 12)
    M["pairs"] = table(q({f"{a} x {b}": p20[a] * 64 + p20[b] for a, b in itertools.combinations(feats, 2)}))
    M["pairs_coarse"] = table(q({f"{a} x {b}": p6[a] * 64 + p6[b] for a, b in itertools.combinations(feats, 2)}))
    dec = [k for k in G if k.startswith(("dec", "mod10 "))]; M["digit_pairs"] = table(q({f"{a} x {b}": G[a] * 10 + G[b] for a, b in itertools.combinations(dec, 2)}), 6)
    M["digit_x_int"] = table(q({f"{a} x {b}": G[a] * 64 + p20[b] for a in dec for b in feats if not a.endswith(" " + b)}), 6)
    M["triples"] = table(q({f"{a} x {b} x {c}": p6[a] * 64 + p6[b] * 8 + p6[c] for a, b, c in itertools.combinations(feats, 3)}))
    print(name, json.dumps(M), round(time.time() - T0), flush=True)
    if name == "p10":
        import lightgbm as lgb
        X = np.stack([cut(A[c], 10 ** 9) if c not in num else A[c] for c in feats] + [G[k] for k in G if k.split(" ")[1] in num] + [s], 1).astype(np.float32); o, its = eta.copy(), []
        for f in range(5):
            idx = np.random.RandomState(f).permutation(np.flatnonzero(fold != f)); a, b = idx[len(idx) // 10:], idx[: len(idx) // 10]
            bst = lgb.train(dict(objective="binary", learning_rate=0.02, num_leaves=5, min_data_in_leaf=2000, feature_fraction=0.3, bagging_fraction=0.7, bagging_freq=1, lambda_l2=50, verbose=-1, num_threads=os.cpu_count()), lgb.Dataset(X[a], y[a], init_score=eta[a]), 1000, valid_sets=[lgb.Dataset(X[b], y[b], init_score=eta[b])], callbacks=[lgb.early_stopping(100, verbose=False)])
            o[fold == f] += bst.predict(X[fold == f], raw_score=True); its.append(bst.best_iteration)
        M["trees_on_top"] = dict(rounds=its, delta_by_fold=[round(auc(y[fold == f], o[fold == f]) - auc(y[fold == f], eta[fold == f]), 6) for f in range(5)]); print(M["trees_on_top"], round(time.time() - T0), flush=True)
        w = LogisticRegression(max_iter=300); Z = np.stack([(A[c] - A[c].mean()) / A[c].std() for c in num], 1).astype(np.float32); w.fit(Z[::3], y[::3]); W = Z * np.abs(w.coef_[0]).astype(np.float32); kn = {}
        for tag, B in dict(all_columns_alike=Z, columns_by_strength=W).items():
            a1, b1 = {k: 0.0 for k in (1, 5, 20, 100)}, {k: 0.0 for k in (1, 5, 20, 100)}
            for f in range(5):
                i = np.flatnonzero(fold == f); Bf, sq = B[i], (B[i] ** 2).sum(1); qs = np.random.RandomState(f).choice(len(i), min(6000, len(i) // 2), replace=False)
                for u in range(0, len(qs), 1000):
                    j = qs[u:u + 1000]; D = sq[None] - 2 * Bf[j] @ Bf.T; D[np.arange(len(j)), j] = np.inf; top = np.argpartition(D, 100, 1)[:, :100]; top = np.take_along_axis(top, np.take_along_axis(D, top, 1).argsort(1), 1)
                    for k in a1:
                        a1[k] += float((r[i[j]][:, None] * r[i[top[:, :k]]]).sum()); b1[k] += float((v[i[j]][:, None] * v[i[top[:, :k]]]).sum())
            kn[tag] = {str(k): round(a1[k] / b1[k] ** 0.5, 2) for k in a1}
        M["neighbour_residual_z"] = kn; print(kn, round(time.time() - T0), flush=True)
    RES["models"][name] = M
RES["minutes"] = round((time.time() - T0) / 60, 1)
json.dump(RES, open(f"{OUT}/x221_result.json", "w"), indent=1); print("DONE", RES["minutes"], flush=True)
