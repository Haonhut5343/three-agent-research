"""X-230 (lane B): take the noise of single values out of the evidence of the generative readers. CPU, no upload.

X-221: residuals of X-63 per exact commute_minutes and monthly_income are large inside a fold and cancel over the folds, so the networks learned the noise of
single values. Per reader and column the evidence is split into  main(v) = mean evidence of the rows with value v  and the rest (what depends on other columns).
rough = main(v) minus a kernel average of main over neighbouring values (columns with one decimal: neighbours with the same integer part only, because the class
rate moves in steps at the integers). No label is used for any of this. Curves are made per fold, because every fold has its own network, and once for the test rows.
table   AUC change when the rough part of one column is removed completely, by reader and width
fixed0  0.3 X-63 + 0.3 X-64 + 0.4 GPT-2 as they are (reference)
plain   the same without the rough parts of commute_minutes (width 4), monthly_income (width 150), age (width 2), chosen before the run, no fit
rough   nested ridge: reference plus all rough parts
full    nested ridge: reference plus rough parts, main effects and rests of all columns
p10     nested ridge: P-10 own plus the rough parts of its own mean score per value
"""
import glob, json, os, sys, time
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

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


def curve(u, inv, e, widths, inside):
    """Mean of e per value and its kernel averages, given back per row. inside: only values with the same integer part are neighbours."""
    n = np.bincount(inv, minlength=len(u)).astype(float); m = np.bincount(inv, e, len(u)) / np.maximum(n, 1); out = []
    for h in widths:
        K = np.exp(-0.5 * ((u[:, None] - u[None]) / h) ** 2)
        if inside:
            K = K * (np.floor(u + 1e-6)[:, None] == np.floor(u + 1e-6)[None])
        K = K * n[None]; out.append((K @ m) / np.maximum(K.sum(1), 1e-9))
    return m[inv], [m[inv] - s[inv] for s in out]


def main():
    d = {k: pd.read_csv(one(v + "_oof.csv")) for k, v in R.items()}; first = d["a"]
    assert all((q.id == first.id).all() and (q.fold == first.fold).all() for q in d.values())
    y, fold, ids = first.y.to_numpy(), first.fold.to_numpy(), first.id.to_numpy(); tid = pd.read_csv(one(R["a"] + "_test.csv")).id.to_numpy()
    comp = os.path.dirname(one("playground-series-s6e12/train.csv")); tr, te = pd.read_csv(comp + "/train.csv").set_index("id").loc[ids], pd.read_csv(comp + "/test.csv").set_index("id").loc[tid]
    feats = [c for c in tr.columns if c != "attrition"]; V, Vt, kind = {}, {}, {}
    for c in feats:
        if pd.api.types.is_numeric_dtype(tr[c]) and not pd.api.types.is_bool_dtype(tr[c]):
            V[c], Vt[c] = np.round(tr[c].to_numpy(float), 1), np.round(te[c].to_numpy(float), 1); lv = len(np.unique(V[c])); kind[c] = "decimal" if (np.abs(V[c] - np.round(V[c])) > 1e-6).any() else "long" if lv > 1000 else "whole" if lv > 12 else "few"
        else:
            m = {v: q for q, v in enumerate(sorted(tr[c].astype(str).unique()))}; V[c], Vt[c], kind[c] = tr[c].astype(str).map(m).to_numpy(float), te[c].astype(str).map(m).fillna(-1).to_numpy(float), "few"
    field = [c for c in feats for _ in range(2 if kind[c] in ("decimal", "long") else 1)]
    WID = dict(decimal=[0.15, 10.0], long=[30.0, 150.0, 600.0], whole=[1.5, 4.0, 10.0])
    Z = {k: np.load(one(v + "_fields.npz")) for k, v in R.items()}
    raw = dict(m=(0.5 * (Z["a"]["oof"].astype(np.float32) + Z["b"]["oof"]), 0.5 * (Z["a"]["test"].astype(np.float32) + Z["b"]["test"])), g=(Z["g"]["oof"].astype(np.float32), Z["g"]["test"].astype(np.float32)))
    assert raw["m"][0].shape[1] == len(field) and raw["g"][0].shape[1] == len(feats) + 1, (raw["m"][0].shape, raw["g"][0].shape, len(field))
    L, Lt = (0.6 * raw["m"][0].sum(1, dtype=float) + 0.4 * raw["g"][0].sum(1, dtype=float)), (0.6 * raw["m"][1].sum(1, dtype=float) + 0.4 * raw["g"][1].sum(1, dtype=float)); p10 = pd.read_csv(one("p10_own_0.0001_oof.csv")).set_index("id").loc[ids].p_yes.to_numpy(); p10t = pd.read_csv(one("p10_own_0.0001_test.csv")).set_index("id").loc[tid].attrition.to_numpy()
    lg = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9))); zp = foldz(p10, fold); P, Pt = lg(p10), lg(p10t)
    index = {}
    for c in feats:
        u = np.unique(np.r_[V[c], Vt[c]]); index[c] = (u, np.searchsorted(u, V[c]), np.searchsorted(u, Vt[c]))

    def split(c, e, et):
        """main, rough parts by width, rest, for OOF rows (one curve per fold) and test rows."""
        u, i, it = index[c]; w = WID.get(kind[c], []); M, Q = np.empty(len(e)), [np.empty(len(e)) for _ in w]
        for f in range(5):
            v = fold == f; a, b = curve(u, i[v], e[v].astype(float), w, kind[c] == "decimal"); M[v] = a
            for q, x in zip(Q, b):
                q[v] = x
        a, b = curve(u, it, et.astype(float), w, kind[c] == "decimal"); return M, Q, e - M, a, b, et - a
    A0 = {"m": auc(y, raw["m"][0].sum(1, dtype=float)), "g": auc(y, raw["g"][0].sum(1, dtype=float)), "mix": auc(y, L), "p10": auc(y, P)}; tab, F, Ft, kindof = {}, [], [], []; plain, plaint = L.copy(), Lt.copy()
    PLAIN = dict(commute_minutes=4.0, monthly_income=150.0, age=2.0)
    for k, share in (("m", 0.6), ("g", 0.4)):
        s = raw[k][0].sum(1, dtype=float)
        for j, c in enumerate(feats):
            col = [t for t, q in enumerate(field) if q == c] if k == "m" else [j]; e, et = raw[k][0][:, col].sum(1), raw[k][1][:, col].sum(1); M, Q, rest, Mt, Qt, restt = split(c, e, et)
            for w, q, qt in zip(WID.get(kind[c], []), Q, Qt):
                tab[f"{k} {c} {w:g}"] = dict(alone=round((auc(y, s - q) - A0[k]) * 1e6, 1), mix=round((auc(y, L - share * q) - A0["mix"]) * 1e6, 1), sd=round(float(q.std()), 4), sd_test=round(float(qt.std()), 4)); F.append(q); Ft.append(qt); kindof.append("rough")
            if c in PLAIN:
                q, qt = curve_one(c, e, et, PLAIN[c], index, fold); plain -= share * q; plaint -= share * qt
            F += [M, rest]; Ft += [Mt, restt]; kindof += ["main", "rest"]
        print(k, json.dumps({a: b for a, b in tab.items() if a.startswith(k)}), round(time.time() - T0), flush=True)
    F, Ft, kindof = np.stack(F, 1).astype(np.float32), np.stack(Ft, 1).astype(np.float32), np.array(kindof); r = kindof == "rough"
    S, info = dict(fixed0=(L, Lt), plain=(plain, plaint)), {}
    s, st, i, w = ridge(np.hstack([L[:, None], F[:, r]]).astype(np.float32), np.hstack([Lt[:, None], Ft[:, r]]).astype(np.float32), y, fold, 1); S["rough"], info["rough"] = (s, st), dict(i, weights={a: round(float(b), 2) for a, b in zip(tab, w[1:-1] / (F[:, r].std(0) + 1e-9))}); print("rough", json.dumps(info["rough"]), round(time.time() - T0), flush=True)
    s, st, i, w = ridge(np.hstack([L[:, None], F]).astype(np.float32), np.hstack([Lt[:, None], Ft]).astype(np.float32), y, fold, 1); S["full"], info["full"] = (s, st), i; print("full", json.dumps(i), round(time.time() - T0), flush=True)
    G, Gt, names = [P], [Pt], []
    for c in feats:
        M, Q, rest, Mt, Qt, restt = split(c, P, Pt)
        for w, q, qt in zip(WID.get(kind[c], []), Q, Qt):
            names.append(f"{c} {w:g}"); tab["p10 " + names[-1]] = dict(alone=round((auc(y, P - q) - A0["p10"]) * 1e6, 1), sd=round(float(q.std()), 4), sd_test=round(float(qt.std()), 4)); G.append(q); Gt.append(qt)
    s, st, i, w = ridge(np.stack(G, 1).astype(np.float32), np.stack(Gt, 1).astype(np.float32), y, fold, 1); S["p10"], info["p10"] = (s, st), i
    res = dict(experiment="X-230", submitted=False, kinds=kind, auc_before=A0, table_micro_auc=tab, variants={})
    for k, (s, st) in S.items():
        q = foldz(s, fold); r_ = dict(auc=round(auc(y, s), 6), auc_fold_norm=round(auc(y, q), 6), against_fixed=compare(y, fold, s, P if k == "p10" else L), corr_p10=round(float(np.corrcoef(q, zp)[0, 1]), 5), sd_test_over_oof=round(float(st.std() / s.std()), 4), on_p10={str(w): compare(y, fold, (1 - w) * zp + w * q, zp) for w in (0.1, 0.2, 0.3, 0.5)}, info=info.get(k))
        res["variants"][k] = r_; print(k, json.dumps(r_), flush=True)
        pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=1 / (1 + np.exp(-s)))).to_csv(f"{OUT}/x230_{k}_oof.csv", index=False); pd.DataFrame(dict(id=tid, attrition=1 / (1 + np.exp(-st)))).to_csv(f"{OUT}/x230_{k}_test.csv", index=False)
    res["minutes"] = round((time.time() - T0) / 60, 1); json.dump(res, open(f"{OUT}/x230_result.json", "w"), indent=1); print("MODEL_RESULT=" + json.dumps(res), flush=True)


def curve_one(c, e, et, h, index, fold):
    u, i, it = index[c]; o = np.empty(len(e))
    for f in range(5):
        v = fold == f; o[v] = curve(u, i[v], e[v].astype(float), [h], False)[1][0]
    return o, curve(u, it, et.astype(float), [h], False)[1][0]


main()
