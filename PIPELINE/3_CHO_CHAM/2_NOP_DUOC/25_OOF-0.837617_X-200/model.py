"""X-200 (lane B, B1): column weights for three readers side by side, X-63, X-64 and GPT-2 (X-71). CPU, no upload.

Inputs: <NAME>_fields.npz of the three readers (out-of-fold evidence per token or column), their OOF and test files, P-10 own OOF.
All fits are nested over the official folds: the scored fold is never used, the ridge strength is picked by leaving out one more fold.
fixed  0.3 X-63 + 0.3 X-64 + 0.4 GPT-2 on logits, no fit at all (reference)
sums   logistic model on the three logits
cols   sums as offset, plus a ridge on the evidence of every token and reader
curve  cols plus the squares of all evidence columns
cross  sums plus products of the evidence of the two kinds of reader, column by column, and of the three logits
trees  small trees from the cols logit on evidence and raw columns
PASS as in the harness: delta against fixed >= 0.0001, lower95 > 0, 4 of 5 folds up. Stop of B1: less than 0.00003 above fixed.
"""
import glob, json, os, sys, time
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"
LAMS = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5]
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


def main():
    d = {k: pd.read_csv(one(v + "_oof.csv")) for k, v in R.items()}; first = d["a"]
    assert all((q.id == first.id).all() and (q.fold == first.fold).all() for q in d.values())
    y, fold, ids = first.y.to_numpy(), first.fold.to_numpy(), first.id.to_numpy()
    E, Et = {}, {}
    for k, v in R.items():
        q = np.load(one(v + "_fields.npz")); E[k], Et[k] = q["oof"].astype(np.float32), q["test"].astype(np.float32); s = E[k].sum(1, dtype=float); p = d[k].p_yes.to_numpy()
        lg = np.log(p / (1 - p)); print(k, E[k].shape, "auc", round(auc(y, s), 6), "file", round(auc(y, p), 6), "corr of sum and file", round(float(np.corrcoef(s, lg)[0, 1]), 6), flush=True)
    tid = pd.read_csv(one(R["a"] + "_test.csv")).id.to_numpy()
    p10 = pd.read_csv(one("p10_own_0.0001_oof.csv")).set_index("id").loc[ids].p_yes.to_numpy(); zp = foldz(p10, fold)
    L, Lt = np.stack([E[k].sum(1, dtype=float) for k in "abg"], 1), np.stack([Et[k].sum(1, dtype=float) for k in "abg"], 1)
    S, info = dict(fixed=(L @ [0.3, 0.3, 0.4], Lt @ [0.3, 0.3, 0.4])), {}
    grid = {f"{w:g}": round(auc(y, L @ [(1 - w) / 2, (1 - w) / 2, w]), 6) for w in (0, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 1)}
    print("gpt weight", grid, flush=True)
    s, st, i, w = ridge(L.astype(np.float32), Lt.astype(np.float32), y, fold, 3, [1e-5]); S["sums"], info["sums"] = (s, st), dict(i, weights=[round(float(q), 4) for q in w[:3] / L.std(0)])
    C, Ct = np.hstack([L] + [E[k] for k in "abg"]).astype(np.float32), np.hstack([Lt] + [Et[k] for k in "abg"]).astype(np.float32)
    s, st, i, w = ridge(C, Ct, y, fold, 3); S["cols"], info["cols"] = (s, st), dict(i, weight_sd=round(float(w[3:-1].std()), 4)); print("cols", json.dumps(info["cols"]), round(time.time() - T0), flush=True)
    m, mt = 0.5 * (E["a"] + E["b"]), 0.5 * (Et["a"] + Et["b"]); sq = lambda e, m0: (e - m0) ** 2
    mm, mg = m.mean(0), E["g"].mean(0)
    Q, Qt = np.hstack([C, np.minimum(sq(m, mm), 9), np.minimum(sq(E["g"], mg), 9)]).astype(np.float32), np.hstack([Ct, np.minimum(sq(mt, mm), 9), np.minimum(sq(Et["g"], mg), 9)]).astype(np.float32)
    s, st, i, _ = ridge(Q, Qt, y, fold, 3); S["curve"], info["curve"] = (s, st), i; print("curve", json.dumps(i), round(time.time() - T0), flush=True)
    tokens, cols = m.shape[1], E["g"].shape[1]
    top = np.argsort(-E["g"].std(0))[:10]; topm = np.argsort(-m.std(0))[:14]
    pr = lambda e, h, l: np.hstack([l, l[:, :1] * l[:, 2:], l[:, :1] ** 2, l[:, 2:] ** 2] + [e[:, topm][:, [i]] * h[:, top] for i in range(len(topm))]).astype(np.float32)
    s, st, i, _ = ridge(pr(m - mm, E["g"] - mg, L), pr(mt - mm, Et["g"] - mg, Lt), y, fold, 3, LAMS[:6]); S["cross"], info["cross"] = (s, st), i; print("cross", json.dumps(i), round(time.time() - T0), flush=True)
    import lightgbm as lgb
    comp = os.path.dirname(one("playground-series-s6e12/train.csv")); tr, te = pd.read_csv(comp + "/train.csv").set_index("id").loc[ids], pd.read_csv(comp + "/test.csv").set_index("id").loc[tid]
    feats = [c for c in tr.columns if c != "attrition"]; A, B = np.empty((len(tr), len(feats)), np.float32), np.empty((len(te), len(feats)), np.float32)
    for j, c in enumerate(feats):
        if pd.api.types.is_numeric_dtype(tr[c]) and not pd.api.types.is_bool_dtype(tr[c]):
            A[:, j], B[:, j] = tr[c], te[c]
        else:  # levels in the order of their name, label-free
            lv = {v: q for q, v in enumerate(sorted(tr[c].astype(str).unique()))}; A[:, j], B[:, j] = tr[c].astype(str).map(lv), te[c].astype(str).map(lv).fillna(-1)
    F, Ft = np.hstack([L, m, E["g"], A]).astype(np.float32), np.hstack([Lt, mt, Et["g"], B]).astype(np.float32)
    o, t, its = np.empty(len(y)), np.zeros(len(tid)), []
    par = dict(objective="binary", learning_rate=0.02, num_leaves=6, min_data_in_leaf=1000, feature_fraction=0.3, bagging_fraction=0.7, bagging_freq=1, lambda_l2=20, verbose=-1, num_threads=os.cpu_count(), metric="auc")
    base, baset = S["cols"]
    for f in range(5):
        v = fold == f; idx = np.flatnonzero(~v); rs = np.random.RandomState(50 + f).permutation(idx); a, b = rs[len(rs) // 10:], rs[: len(rs) // 10]
        bst = lgb.train(par, lgb.Dataset(F[a], y[a], init_score=base[a]), 1500, valid_sets=[lgb.Dataset(F[b], y[b], init_score=base[b])], callbacks=[lgb.early_stopping(150, verbose=False)])
        o[v] = base[v] + bst.predict(F[v], raw_score=True); t += (baset + bst.predict(Ft, raw_score=True)) / 5; its.append(bst.best_iteration)
    S["trees"], info["trees"] = (o, t), dict(rounds=its); print("trees", its, round(time.time() - T0), flush=True)
    res = dict(experiment="X-200", submitted=False, gpt_weight=grid, tokens=tokens, columns=cols, p10_own=round(auc(y, p10), 6), variants={})
    for k, (s, st) in S.items():
        q = foldz(s, fold); r = dict(auc=round(auc(y, s), 6), auc_fold_norm=round(auc(y, q), 6), against_fixed=compare(y, fold, s, S["fixed"][0]), corr_p10=round(float(np.corrcoef(q, zp)[0, 1]), 5), sd_test_over_oof=round(float(st.std() / s.std()), 4),
                                 on_p10={str(w): compare(y, fold, (1 - w) * zp + w * q, zp) for w in (0.1, 0.2, 0.3, 0.5)}, info=info.get(k))
        res["variants"][k] = r; print(k, json.dumps(r), flush=True)
        pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=1 / (1 + np.exp(-s)))).to_csv(f"{OUT}/x200_{k}_oof.csv", index=False)
        pd.DataFrame(dict(id=tid, attrition=1 / (1 + np.exp(-st)))).to_csv(f"{OUT}/x200_{k}_test.csv", index=False)
    res["minutes"] = round((time.time() - T0) / 60, 1)
    json.dump(res, open(f"{OUT}/x200_result.json", "w"), indent=1); print("MODEL_RESULT=" + json.dumps(res), flush=True)


main()
