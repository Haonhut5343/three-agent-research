"""X-210 (lane B, B2): everything the 5000 original rows can say about the class, on top of our best files. CPU, no upload.

All scores are learned from the original table and its labels only, so they need no folds here: logistic models (linear, and with whole-number steps), boosting, random forest,
extra trees, discriminant analysis, neighbours, and the smoothed log class ratio per value of every column (27 scores). Then nested ridge of all of them on the fixed
generative mix and on P-10 own. formula: which written form fits the original label best (10-fold log-loss of the original rows)?
PASS: delta >= 0.0001 on P-10 own. Below +0.00003 on both: B2 is closed, the four runs of the stop rule are the four groups linear, trees, neighbours, values.
"""
import glob, json, os, sys, time
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"
LAMS = [1.0, 0.3, 1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4]
R = dict(a="x63_gentf_split", b="x63_gentf_split_s2002", g="x71_gpt2_fixed_order")
T0 = time.time()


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
            d = np.linalg.solve(H / n + np.diag(pen) + 1e-10 * np.eye(k + 1), g / n + pen * w); d *= min(1.0, 4.0 / max(np.abs(d).max(), 1e-12)); w = w - d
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


def main():
    d = {k: pd.read_csv(one(v + "_oof.csv")) for k, v in R.items()}; first = d["a"]
    y, fold, ids = first.y.to_numpy(), first.fold.to_numpy(), first.id.to_numpy(); tid = pd.read_csv(one(R["a"] + "_test.csv")).id.to_numpy()
    comp = os.path.dirname(one("playground-series-s6e12/train.csv")); tr, te, og = pd.read_csv(comp + "/train.csv").set_index("id").loc[ids], pd.read_csv(comp + "/test.csv").set_index("id").loc[tid], pd.read_csv(one("employee_attrition_hr_2026.csv"))
    feats = [c for c in tr.columns if c != "attrition"]; yo = og.attrition.astype(str).isin(["Yes", "1", "True"]).to_numpy(int); num = [c for c in feats if pd.api.types.is_numeric_dtype(tr[c]) and not pd.api.types.is_bool_dtype(tr[c])]
    cols = {"o": {}, "a": {}, "t": {}}
    for c in feats:
        lv = None if c in num else {v: q for q, v in enumerate(sorted(tr[c].astype(str).unique()))}
        for k, D in (("o", og), ("a", tr), ("t", te)):
            cols[k][c] = D[c].to_numpy(float) if c in num else D[c].astype(str).map(lv).fillna(-1).to_numpy(float)
    cat = [c for c in feats if c not in num]; dec = [c for c in num if (np.abs(cols["o"][c] - np.round(cols["o"][c])) > 1e-6).any()]

    def lin(k):
        return np.stack([cols[k][c] for c in num] + [(cols[k][c] == q).astype(float) for c in cat for q in range(int(cols["a"][c].max()) + 1)], 1)

    def step(k):  # one indicator per whole number and column, up to 12 levels
        out = [lin(k)]
        for c in num:
            f = np.floor(cols[k][c] + 1e-6); e = np.unique(np.quantile(np.floor(cols["o"][c] + 1e-6), np.linspace(0.03, 0.97, 12)))
            out.append((f[:, None] >= e[None]).astype(float))
        return np.hstack(out)

    def square(k):
        x = (np.stack([cols[k][c] for c in num], 1) - np.array([cols["o"][c].mean() for c in num])) / np.array([cols["o"][c].std() for c in num]); return np.hstack([lin(k), x ** 2])

    raw = lambda k: np.stack([cols[k][c] for c in feats], 1); LR = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
    M = {"linear 0.001": (LR(0.001), lin), "linear 0.01": (LR(0.01), lin), "linear 1": (LR(1.0), lin), "steps 0.001": (LR(0.001), step), "steps 0.003": (LR(0.003), step), "squares 0.003": (LR(0.003), square),
         "lda": (make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage=0.3)), lin), "qda": (make_pipeline(StandardScaler(), QuadraticDiscriminantAnalysis(reg_param=0.5)), lin),
         "boosting": (HistGradientBoostingClassifier(max_iter=150, learning_rate=0.03, max_leaf_nodes=5, l2_regularization=20, random_state=0), raw), "forest": (RandomForestClassifier(600, min_samples_leaf=8, max_features=0.3, n_jobs=-1, random_state=0), raw),
         "extra trees": (ExtraTreesClassifier(600, min_samples_leaf=5, max_features=0.4, n_jobs=-1, random_state=0), raw), "neighbours 60": (make_pipeline(StandardScaler(), KNeighborsClassifier(60, n_jobs=-1)), lin)}
    lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); cv = StratifiedKFold(10, shuffle=True, random_state=1); form, F, Ft, names = {}, [], [], []
    for n, (m, f) in M.items():
        p = np.clip(cross_val_predict(m, f("o"), yo, cv=cv, method="predict_proba")[:, 1], 1e-4, 1 - 1e-4); m.fit(f("o"), yo); s, st = lg(m.predict_proba(f("a"))[:, 1]), lg(m.predict_proba(f("t"))[:, 1])
        form[n] = dict(auc_cv=round(auc(yo, p), 4), logloss_cv=round(logloss(yo, lg(p)), 5), auc_competition=round(auc(y, s), 5)); F.append(s); Ft.append(st); names.append(n); print(n, json.dumps(form[n]), round(time.time() - T0), flush=True)
    pr = np.log(yo.mean() / (1 - yo.mean()))
    for c in feats:  # log class ratio per value: whole numbers for decimals, twelve groups for long columns, shrunk with 30 rows
        g = lambda k: np.floor(cols[k][c] + 1e-6) if len(np.unique(np.floor(cols["o"][c] + 1e-6))) <= 40 else np.searchsorted(np.quantile(cols["o"][c], np.linspace(0, 1, 13)[1:-1]), cols[k][c]).astype(float)
        u, inv = np.unique(g("o"), return_inverse=True); n, k = np.bincount(inv), np.bincount(inv, yo); r = lg((k + 30 * yo.mean()) / (n + 30)) - pr
        at = lambda z: np.where(u[np.clip(np.searchsorted(u, z), 0, len(u) - 1)] == z, r[np.clip(np.searchsorted(u, z), 0, len(u) - 1)], 0.0)
        F.append(at(g("a"))); Ft.append(at(g("t"))); names.append("value " + c)
    F, Ft = np.stack(F, 1).astype(np.float32), np.stack(Ft, 1).astype(np.float32)
    E = {k: np.load(one(v + "_fields.npz")) for k, v in R.items()}; L, Lt = [sum(w * E[k][q].sum(1, dtype=float) for k, w in (("a", 0.3), ("b", 0.3), ("g", 0.4))) for q in ("oof", "test")]
    p10, p10t = pd.read_csv(one("p10_own_0.0001_oof.csv")).set_index("id").loc[ids].p_yes.to_numpy(), pd.read_csv(one("p10_own_0.0001_test.csv")).set_index("id").loc[tid].attrition.to_numpy(); ll = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
    res = dict(experiment="X-210", submitted=False, original=form, variants={}); G = dict(linear=[i for i, n in enumerate(names) if n.split()[0] in ("linear", "steps", "squares", "lda", "qda")], trees=[i for i, n in enumerate(names) if n.split()[0] in ("boosting", "forest", "extra")], neighbours=[i for i, n in enumerate(names) if n.startswith("neigh")], values=[i for i, n in enumerate(names) if n.startswith("value")], all=list(range(len(names))))
    for bname, (b, bt) in dict(mix=(L, Lt), p10=(ll(p10), ll(p10t))).items():
        sp = lambda s: np.hstack([s[:, None], np.maximum(s[:, None] - np.quantile(b, [0.1, 0.3, 0.5, 0.7, 0.9, 0.98]), 0)])  # calibration of the base is free, so it cannot look like a gain
        B, Bt = sp(b), sp(bt); s0, _, _, _ = ridge(B.astype(np.float32), Bt.astype(np.float32), y, fold, B.shape[1], [1e-3])
        for g, i in G.items():
            s, st, info, w = ridge(np.hstack([B, F[:, i]]).astype(np.float32), np.hstack([Bt, Ft[:, i]]).astype(np.float32), y, fold, B.shape[1])
            res["variants"][f"{bname} + {g}"] = dict(auc=round(auc(y, s), 6), base=round(auc(y, s0), 6), against_base=compare(y, fold, s, s0), logloss_gain_units=round((logloss(y, s0) - logloss(y, s)) * len(y), 1), info=info); print(bname, g, json.dumps(res["variants"][f"{bname} + {g}"]), round(time.time() - T0), flush=True)
            if g == "all":
                pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=1 / (1 + np.exp(-s)))).to_csv(f"{OUT}/x210_{bname}_oof.csv", index=False); pd.DataFrame(dict(id=tid, attrition=1 / (1 + np.exp(-st)))).to_csv(f"{OUT}/x210_{bname}_test.csv", index=False)
    res["minutes"] = round((time.time() - T0) / 60, 1); json.dump(res, open(f"{OUT}/x210_result.json", "w"), indent=1); print("MODEL_RESULT=" + json.dumps(res), flush=True)


main()
