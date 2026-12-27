"""X-240 (lane B, B3): exact values and the original rows behind them. CPU, no upload.

X-230 showed real signal in exact values, above all monthly_income. Questions, column by column:
signal  how large is the effect of a single value beyond a smooth curve? r = y - p of a score without the rough part of this column. The product of the summed residuals
        of the same value in different folds gives the variance of the true effect (tau) without the noise.
origin  is that effect explained by the label of the original rows with the same value? z of the score test: sum r (f - mean f) / sqrt(sum p(1-p) (f - mean f)^2).
        f = original class rate at the value (shrunk with 2 rows) and f = number of original rows with the value. Against the smooth score, the generative mix and P-10 own.
rows    income finds its original rows. f = original label times the share of other columns that agree, by number of agreeing columns.
encode  residual target encoding of exact values on top of the mix and of P-10 own: effect of a value = sum r / (sum p(1-p) + lam) from the other folds, lam by the other folds.
"""
import glob, itertools, json, os, sys, time
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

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


def calibrate(s, y, fold):
    o = np.empty(len(s))
    for f in range(5):
        t = fold != f; sp = SplineTransformer(n_knots=12, degree=3, knots="quantile").fit(s[t][:, None]); m = LogisticRegression(C=100, max_iter=500).fit(sp.transform(s[t][:, None]), y[t]); o[~t] = m.decision_function(sp.transform(s[~t][:, None]))
    return o


def zscore(r, v, f):
    f = f - (f * v).sum() / v.sum(); return round(float((r * f).sum() / np.sqrt((v * f * f).sum() + 1e-12)), 2)


def main():
    d = {k: pd.read_csv(one(v + "_oof.csv")) for k, v in R.items()}; first = d["a"]
    y, fold, ids = first.y.to_numpy(), first.fold.to_numpy(), first.id.to_numpy(); tid = pd.read_csv(one(R["a"] + "_test.csv")).id.to_numpy()
    comp = os.path.dirname(one("playground-series-s6e12/train.csv")); tr, te, og = pd.read_csv(comp + "/train.csv").set_index("id").loc[ids], pd.read_csv(comp + "/test.csv").set_index("id").loc[tid], pd.read_csv(one("employee_attrition_hr_2026.csv"))
    feats = [c for c in tr.columns if c != "attrition"]; yo = og.attrition.astype(str).isin(["Yes", "1", "True"]).to_numpy(int); num = [c for c in feats if pd.api.types.is_numeric_dtype(tr[c]) and not pd.api.types.is_bool_dtype(tr[c])]
    A, T, O = {}, {}, {}
    for c in feats:
        if c in num:
            A[c], T[c], O[c] = [np.round(D[c].to_numpy(float) * 10).astype(np.int64) for D in (tr, te, og)]
        else:
            lv = {v: q for q, v in enumerate(sorted(tr[c].astype(str).unique()))}; A[c], T[c], O[c] = [D[c].astype(str).map(lv).fillna(-1).to_numpy(np.int64) for D in (tr, te, og)]
    E = {k: np.load(one(v + "_fields.npz")) for k, v in R.items()}; L, Lt = [sum(w * E[k][q].sum(1, dtype=float) for k, w in (("a", 0.3), ("b", 0.3), ("g", 0.4))) for q in ("oof", "test")]
    zp = foldz(pd.read_csv(one("p10_own_0.0001_oof.csv")).set_index("id").loc[ids].p_yes.to_numpy(), fold); zpt = z(pd.read_csv(one("p10_own_0.0001_test.csv")).set_index("id").loc[tid].attrition.to_numpy())
    B = dict(mix=calibrate(L, y, fold), p10=calibrate(zp, y, fold)); res = dict(experiment="X-240", submitted=False, base={k: round(auc(y, s), 6) for k, s in B.items()}, signal={}, origin={}, encode={}, variants={}); print(res["base"], flush=True)
    pr = lambda e: 1 / (1 + np.exp(-e)); r = {k: y - pr(s) for k, s in B.items()}; v = {k: pr(s) * (1 - pr(s)) for k, s in B.items()}
    G = 5 * 10 ** 6
    for c in num:
        u, i = np.unique(A[c], return_inverse=True); k = len(u); uo, io = np.unique(O[c], return_inverse=True); no, so = np.bincount(io).astype(float), np.bincount(io, yo)
        # smooth score: replace the mean score of a value by its kernel average, neighbours inside one whole number for decimals
        whole = not (A[c] % 10).any(); long = k > 1000; w = 1500.0 if long else 40.0 if whole else 4.0; smooth = B["mix"].copy()
        if k > 12:
            n = np.bincount(i).astype(float); m = np.bincount(i, B["mix"]) / n; K = np.exp(-0.5 * ((u[:, None] - u[None]) / w) ** 2) * n[None]
            if not whole:
                K = K * ((u // 10)[:, None] == (u // 10)[None])
            smooth = smooth - m[i] + ((K @ m) / K.sum(1))[i]
        p0 = pr(smooth); rs, vs = y - p0, p0 * (1 - p0); g = i + k * fold; a, b = np.bincount(g, rs, 5 * k).reshape(5, k), np.bincount(g, vs, 5 * k).reshape(5, k)
        if k > 12:  # curve of the residual itself is removed as well, value by value around the kernel average
            t = (a.sum(0) @ np.where(True, K / n[None], 0).T) / (b.sum(0) @ (K / n[None]).T); a = a - b * t[None]
        num_, den = (a.sum(0) ** 2 - (a ** 2).sum(0)).sum(), (b.sum(0) ** 2 - (b ** 2).sum(0)).sum(); null = np.sqrt(2 * sum((b[p] * b[q]).sum() for p in range(5) for q in range(5) if p != q))
        res["signal"][c] = dict(values=k, tau=round(float(np.sign(num_) * np.sqrt(abs(num_ / den))), 4), z=round(float(num_ / null), 1), noise_sd_of_a_value=round(float(np.median(b.sum(0)) ** -0.5), 3))
        at = np.clip(np.searchsorted(uo, A[c]), 0, len(uo) - 1); hit = uo[at] == A[c]; rate = np.where(hit, (so[at] + 2 * yo.mean()) / (no[at] + 2), yo.mean()); cnt = np.where(hit, np.minimum(no[at], 20), 0)
        res["origin"][c] = dict(rate_smooth=zscore(rs, vs, rate), rate_mix=zscore(r["mix"], v["mix"], rate), rate_p10=zscore(r["p10"], v["p10"], rate), count_smooth=zscore(rs, vs, cnt), count_p10=zscore(r["p10"], v["p10"], cnt), absent_smooth=zscore(rs, vs, (~hit).astype(float)))
        print(c, json.dumps(res["signal"][c]), json.dumps(res["origin"][c]), flush=True)
    # original rows behind an income
    c = "monthly_income" if "monthly_income" in num else max(num, key=lambda q: len(np.unique(A[q]))); order = np.argsort(O[c], kind="stable"); so_ = O[c][order]; lo, hi = np.searchsorted(so_, A[c], "left"), np.searchsorted(so_, A[c], "right"); n = hi - lo; other = [q for q in feats if q != c]
    best, lab, tot = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    for q in range(int(n.max())):
        j = np.flatnonzero(n > q); o = order[lo[j] + q]; k = sum((A[f][j] == O[f][o]).astype(int) for f in other); t = k > best[j]; best[j[t]] = k[t]; lab[j[t]] = yo[o[t]]; tot[j] += yo[o]
    rng = np.random.RandomState(0); perm = rng.permutation(len(O[c])); hist = np.bincount(best[n > 0].astype(int), minlength=27).tolist(); ctrl = np.zeros(len(y))
    for q in range(int(n.max())):  # control: the same number of original rows, but from the next income
        j = np.flatnonzero(n > q); o = order[np.minimum(lo[j] + q + 7, len(order) - 1)]; k = sum((A[f][j] == O[f][o]).astype(int) for f in other); ctrl[j] = np.maximum(ctrl[j], k)
    by = {}
    for k in range(int(best.max()) + 1):
        t = (n > 0) & (best == k)
        if t.sum() > 300:
            by[k] = dict(rows=int(t.sum()), rate_if_original_yes=round(float(y[t & (lab == 1)].mean()), 4) if (t & (lab == 1)).any() else None, rate_if_original_no=round(float(y[t & (lab == 0)].mean()), 4) if (t & (lab == 0)).any() else None, z_p10=zscore(r["p10"][t], v["p10"][t], lab[t]), z_mix=zscore(r["mix"][t], v["mix"][t], lab[t]))
    res["rows"] = dict(column=c, matches=hist, matches_of_next_income=np.bincount(ctrl[n > 0].astype(int), minlength=27).tolist(), by_matches=by); print("rows", json.dumps(res["rows"]), round(time.time() - T0), flush=True)
    # residual target encoding
    lams = [5.0, 15, 50, 150, 500, 2000]; keys = {f"exact {q}": (A[q], T[q]) for q in num}; keys["income x job_level"] = (A[c] * 8 + A[num[1]], T[c] * 8 + T[num[1]])
    for q in feats:
        if q != c:
            keys[f"{c} x {q}"] = (A[c] * 100 + np.minimum(np.searchsorted(np.unique(np.quantile(A[q], np.linspace(0, 1, 4)[1:-1])), A[q], side="right"), 99), T[c] * 100 + np.minimum(np.searchsorted(np.unique(np.quantile(A[q], np.linspace(0, 1, 4)[1:-1])), T[q], side="right"), 99))
    kept = {"mix": [], "p10": []}
    for name, (ka, kt) in keys.items():
        u, i = np.unique(ka, return_inverse=True); k = len(u); it = np.clip(np.searchsorted(u, kt), 0, k - 1); ht = u[it] == kt; out = {}
        for b in B:
            g = i + k * fold; a_, b_ = np.bincount(g, r[b], 5 * k).reshape(5, k), np.bincount(g, v[b], 5 * k).reshape(5, k); o, picks, X = B[b].copy(), [], np.empty(len(y))
            eff = lambda fs, l: a_[fs].sum(0) / (b_[fs].sum(0) + l)
            for f in range(5):
                rest = [q for q in range(5) if q != f]; ll = []
                for l in lams:
                    ll.append(np.mean([logloss(y[fold == q], B[b][fold == q] + eff([x for x in rest if x != q], l)[i[fold == q]]) for q in rest]))
                l = lams[int(np.argmin(ll))]; picks.append(l); X[fold == f] = eff(rest, l)[i[fold == f]]
            o = B[b] + X; out[b] = dict(delta=round((auc(y, o) - auc(y, B[b])) * 1e6, 1), units=round((logloss(y, B[b]) - logloss(y, o)) * len(y), 1), lam=picks)
            if out[b]["units"] > 3:
                lf = float(np.median(picks)); kept[b].append((name, X, np.where(ht, eff(list(range(5)), lf)[it], 0.0)))
        res["encode"][name] = out; print(name, json.dumps(out), round(time.time() - T0), flush=True)
    for b, (s, st) in dict(mix=(L, Lt), p10=(zp, zpt)).items():
        if kept[b]:
            F, Ft = np.stack([s] + [q[1] for q in kept[b]], 1).astype(np.float32), np.stack([st] + [q[2] for q in kept[b]], 1).astype(np.float32); o, t, info, w = ridge(F, Ft, y, fold, 1)
            res["variants"][b] = dict(auc=round(auc(y, o), 6), used=[q[0] for q in kept[b]], against_base=compare(y, fold, o, s), corr_p10=round(float(np.corrcoef(foldz(o, fold), zp)[0, 1]), 5), on_p10={str(q): compare(y, fold, (1 - q) * zp + q * foldz(o, fold), zp) for q in (0.1, 0.3, 0.5, 1.0)}, sd_test_over_oof=round(float(t.std() / o.std()), 4), info=info); print(b, json.dumps(res["variants"][b]), flush=True)
            pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=pr(o))).to_csv(f"{OUT}/x240_{b}_oof.csv", index=False); pd.DataFrame(dict(id=tid, attrition=pr(t))).to_csv(f"{OUT}/x240_{b}_test.csv", index=False)
    res["minutes"] = round((time.time() - T0) / 60, 1); json.dump(res, open(f"{OUT}/x240_result.json", "w"), indent=1); print("MODEL_RESULT=" + json.dumps(res), flush=True)


main()
