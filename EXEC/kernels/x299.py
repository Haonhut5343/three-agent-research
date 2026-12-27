"""Gain check of finished models (lane B). CPU, no upload. What does each new file add to X-63, to the generative mix and to P-10 own at fixed weights, all five folds?
Then a nested ridge on P-10 own plus all new files, and the residual scan of X-221 for the files in SCAN. Edit NEW and SCAN, nothing else."""
import glob, itertools, json, os, sys, time
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"
NEW = ["x270_bayes_pairs", "x260_bayes_additive"]
SCAN = ["x270_bayes_pairs"]
LAMS = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5]
T0 = time.time(); RES = dict(experiment="X-299", submitted=False, new=NEW, gain={}, scan={})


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


def newton(X, y, lams, free):
    """Logistic model, ridge lam / 2 * |w|^2 on standardised columns, the first `free` columns and the intercept without ridge. One row of weights per lam."""
    n, k = X.shape; w = np.zeros(k + 1); w[k] = np.log(y.mean() / (1 - y.mean())); out = []
    for lam in lams:
        pen = np.full(k + 1, lam); pen[:free] = 0; pen[k] = 0
        for it in range(12):
            g, H = np.zeros(k + 1), np.zeros((k + 1, k + 1))
            for s in range(0, n, 60000):
                x = X[s:s + 60000]; p = 1 / (1 + np.exp(-(x @ w[:k].astype(np.float32) + w[k]))); r = (p - y[s:s + 60000]).astype(np.float32); v = np.sqrt(p * (1 - p)).astype(np.float32)[:, None]
                xv = x * v; H[:k, :k] += xv.T @ xv; c = (xv * v).sum(0); H[:k, k] += c; H[k, :k] += c; H[k, k] += float((v * v).sum())
                g[:k] += x.T @ r; g[k] += float(r.sum())
            d = np.linalg.solve(H / n + np.diag(pen) + 1e-10 * np.eye(k + 1), g / n + pen * w); w = w - d
            if np.abs(d).max() < 1e-4:
                break
        out.append(w.copy())
    return out


def logloss(y, s):
    return float(np.mean(np.logaddexp(0, s) - y * s))


def ridge(F, Ft, y, fold, free, lams=LAMS):
    """Nested logits on OOF rows, logits on test rows, AUC of every fixed lam."""
    mu, sd = F.mean(0), F.std(0) + 1e-9; X, Xt = np.clip((F - mu) / sd, -6, 6).astype(np.float32), np.clip((Ft - mu) / sd, -6, 6).astype(np.float32)  # label-free scaling
    hold, k = {}, X.shape[1]
    for f in range(5):
        for g in range(f, 5):
            t = (fold != f) & (fold != g)
            for l, w in zip(lams, newton(X[t], y[t], lams, free)):
                for h in {f, g}:
                    v = fold == h; hold[(f, g, h, l)] = X[v] @ w[:k] + w[k]
    path = {l: np.empty(len(y)) for l in lams}; o, picked = np.empty(len(y)), []
    for f in range(5):
        v = fold == f
        for l in lams:
            path[l][v] = hold[(f, f, f, l)]
        rest = [g for g in range(5) if g != f]
        best = min(lams, key=lambda l: np.mean([logloss(y[fold == g], hold[(min(f, g), max(f, g), g, l)]) for g in rest]))
        o[v] = path[best][v]; picked.append(best)
    final = min(lams, key=lambda l: np.mean([logloss(y[fold == g], path[l][fold == g]) for g in range(5)]))
    w = newton(X, y, lams[: lams.index(final) + 1], free)[-1]
    return o, Xt @ w[:k] + w[k], dict(picked=picked, final=final, auc_by_lam={str(l): round(auc(y, path[l]), 6) for l in lams}, columns=k), w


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



d = pd.read_csv(one("p10_own_0.0001_oof.csv")).set_index("id").loc[tr.id]; y, fold = d.y.to_numpy(), d.fold.to_numpy()
load = lambda n: foldz(pd.read_csv(one(n + "_oof.csv")).set_index("id").loc[tr.id].p_yes.to_numpy(), fold)
B = dict(p10=foldz(d.p_yes.to_numpy(), fold), x63=load("x63_gentf_split")); Z = {n: load(n) for n in NEW}
for n, q in Z.items():
    RES["gain"][n] = dict(auc=round(auc(y, q), 6), folds=[round(auc(y[fold == f], q[fold == f]), 6) for f in range(5)], corr={k: round(float(np.corrcoef(q, b)[0, 1]), 4) for k, b in B.items()}, on={k: {str(w): compare(y, fold, (1 - w) * b + w * q, b) for w in (0.05, 0.1, 0.2, 0.3, 0.5)} for k, b in B.items()}); print(n, json.dumps(RES["gain"][n]), flush=True)
F = np.stack([B["p10"]] + list(Z.values()), 1).astype(np.float32); s, _, i, w = ridge(F, F[:10], y, fold, 0, [1e-3, 1e-4]); RES["ridge_with_p10"] = dict(auc=round(auc(y, s), 6), against_p10=compare(y, fold, s, B["p10"]), weights=[round(float(q), 4) for q in w[:-1]]); print("ridge", json.dumps(RES["ridge_with_p10"]), flush=True)
p20, p6 = {c: cut(A[c], 20) for c in feats}, {c: cut(A[c], 6) for c in feats}
for n in SCAN:
    s, eta = Z[n], np.empty(len(y))
    for f in range(5):
        t = fold != f; sp = SplineTransformer(n_knots=12, degree=3, knots="quantile").fit(s[t][:, None]); m = LogisticRegression(C=100, max_iter=500).fit(sp.transform(s[t][:, None]), y[t]); eta[~t] = m.decision_function(sp.transform(s[~t][:, None]))
    p = 1 / (1 + np.exp(-eta)); r, v = y - p, p * (1 - p)
    for f in range(5):
        r[fold == f] -= v[fold == f] * r[fold == f].sum() / v[fold == f].sum()
    q = lambda P: {k: scan(g, r, v, fold) for k, g in P.items()}; M = dict(logloss=round(logloss(y, eta), 6))
    M["single"] = table(q({**G, **{"exact " + c: A[c] for c in num}}), 12); M["pairs"] = table(q({f"{a} x {b}": p20[a] * 64 + p20[b] for a, b in itertools.combinations(feats, 2)}), 25); M["pairs_coarse"] = table(q({f"{a} x {b}": p6[a] * 64 + p6[b] for a, b in itertools.combinations(feats, 2)}), 25); M["triples"] = table(q({f"{a} x {b} x {c}": p6[a] * 64 + p6[b] * 8 + p6[c] for a, b, c in itertools.combinations(feats, 3)}), 15)
    RES["scan"][n] = M; print(n, json.dumps(M), round(time.time() - T0), flush=True)
RES["minutes"] = round((time.time() - T0) / 60, 1); json.dump(RES, open(f"{OUT}/x299_result.json", "w"), indent=1); print("DONE", RES["minutes"], flush=True)
