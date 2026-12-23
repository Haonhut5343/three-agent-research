"""Shared harness for one model family. tools/build_kernel.py joins it with EXEC/models/<name>.py into one Kaggle script.

The model file defines NAME and fit_predict(Xi, yi, Xv, yv, others, num, cat, seed) -> (list of probabilities, info).
REF = X-01 blend (OOF 0.836531): rank mean of lgb_raw, lgb_te, lgb_res.
PRIMARY test, the same for every family: AUC(0.75 REF + 0.25 R(model)) - AUC(REF). A new fourth member with equal share.
Without the X-01 kernel output attached, only the standalone AUC is reported. No submission.
"""
import argparse, glob, hashlib, json, os, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

warnings.filterwarnings("ignore", message=".*iprint.*")
DIGEST = "6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67"  # reported by A-003
CODE = "c15377c47b57"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
REFS = ["blend", "lgb_raw", "lgb_te", "lgb_res"]


def rank01(s):
    return rankdata(s) / len(s)


def split_digest(ids, fold, y):
    o = np.argsort(ids, kind="stable")
    rows = "".join(f"{i},{f},{t}\n" for i, f, t in zip(ids[o].tolist(), fold[o].tolist(), y[o].tolist()))
    return hashlib.sha256(rows.encode()).hexdigest()


def placements(y, s):
    """DeLong components: P(score beats a random opposite-class row), ties count half."""
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    r = rankdata(np.r_[pos, neg])
    return (r[:m] - rankdata(pos)) / n, 1 - (r[m:] - rankdata(neg)) / m


def auc(y, s):
    return float(placements(y, s)[0].mean())


def compare(y, fold, a, b):
    """Paired AUC(a) - AUC(b) with a DeLong 95% interval and the fixed decision rule.

    The interval covers row sampling only, not training variance. mean_fold_delta ignores
    score offsets between folds; distrust a PASS when it disagrees with delta.
    """
    pa, na = placements(y, a)
    pb, nb = placements(y, b)
    d = float(pa.mean() - pb.mean())
    se = float(np.sqrt(np.var(pa - pb, ddof=1) / len(pa) + np.var(na - nb, ddof=1) / len(na)))
    folds = [auc(y[fold == f], a[fold == f]) - auc(y[fold == f], b[fold == f]) for f in range(5)]
    lo, hi = d - 1.96 * se, d + 1.96 * se
    up = sum(x > 0 for x in folds)
    verdict = "PASS" if d >= 1e-4 and lo > 0 and up >= 4 else "REJECT" if hi < 1e-4 else "INCONCLUSIVE"
    return dict(delta=d, mean_fold_delta=float(np.mean(folds)), lower95=lo, upper95=hi, fold_deltas=folds, folds_up=up, verdict=verdict)


def encode(train, test):
    """Label-free integer codes. Real columns keep their exact values."""
    feats = [c for c in train.columns if c not in ("id", "attrition")]
    X, Xt, num, cat = np.empty((len(train), len(feats))), np.empty((len(test), len(feats))), [], []
    for j, c in enumerate(feats):
        if pd.api.types.is_numeric_dtype(train[c]) and not pd.api.types.is_bool_dtype(train[c]):
            X[:, j], Xt[:, j] = train[c], test[c]
            num.append(j)
        else:
            lv = {v: k for k, v in enumerate(sorted(train[c].astype(str).unique()))}
            X[:, j] = train[c].astype(str).map(lv)
            Xt[:, j] = test[c].astype(str).map(lv).fillna(-1)
            cat.append(j)
    assert np.isfinite(X).all() and np.isfinite(Xt).all(), "missing values are not expected"
    return X, Xt, num, cat


def load_ref(folder, ids, fold, y):
    """Private X-01 OOF, accepted only when ids, folds and labels match this run."""
    if folder is None:
        folder = os.path.dirname(glob.glob("/kaggle/input/**/x01_oof_blend.csv", recursive=True)[0])
    out = {}
    for k in REFS:
        d = pd.read_csv(f"{folder}/x01_oof_{k}.csv").set_index("id").loc[ids]
        assert len(d) == len(ids) and (d.fold.to_numpy() == fold).all() and (d.y.to_numpy() == y).all(), k
        out[k] = d.p_yes.to_numpy()
    return out


def run(X, y, Xt, num, cat, fold, seed, out, digest, fold_list=range(5)):
    """Saves every finished fold, so a restarted kernel in the same folder resumes."""
    oof, test, info = np.full(len(y), np.nan), np.zeros(len(Xt)), []
    for f in fold_list:
        tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        i, v = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=2000 + f).split(tr, y[tr]))
        i, v = tr[i], tr[v]
        path, key = f"{out}/{NAME}_s{seed}_fold{f}.npz", f"{digest}-{CODE}-{seed}-{len(Xt)}"
        if os.path.exists(path) and str(np.load(path)["key"]) == key:
            z = np.load(path)
            pva, pte, row = z["pva"], z["pte"], json.loads(str(z["row"]))
        else:
            t0 = time.time()
            (pva, pte), extra = fit_predict(X[i].copy(), y[i].copy(), X[v].copy(), y[v].copy(), [X[va].copy(), Xt.copy()], list(num), list(cat), seed + f)
            assert len(pva) == len(va) and len(pte) == len(Xt) and np.isfinite(pva).all() and np.isfinite(pte).all()
            row = dict(fold=int(f), auc=round(auc(y[va], pva), 6), sec=round(time.time() - t0, 1),
                       info={k: (v if isinstance(v, (int, float, str)) else str(v)[:80]) for k, v in extra.items()})
            np.savez_compressed(path, pva=pva, pte=pte, row=json.dumps(row), key=key)
        oof[va] = pva
        test += pte / len(fold_list)
        info.append(row)
        print(json.dumps(row), flush=True)
    return oof, test, info


def summarize(y, fold, p, old):
    res = dict(oof_auc={NAME: auc(y, p)})
    if old:
        ref = old["blend"]
        res["oof_auc"].update({"x01_" + k: auc(y, v) for k, v in old.items()})
        s = 0.75 * ref + 0.25 * rank01(p)
        res["oof_auc"]["ref_plus_model"] = auc(y, s)
        res["comparisons"] = {"ref_plus_model-ref": compare(y, fold, s, ref), f"{NAME}-lgb_te": compare(y, fold, p, old["lgb_te"])}
        res["spearman_with_ref"] = float(np.corrcoef(rank01(p), rank01(ref))[0, 1])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--ref", help="folder with x01_oof_*.csv"); ap.add_argument("--out", default=".")
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--any-data", action="store_true", help="tests only: skip the official split check")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    if a.data is None:
        hits = glob.glob("/kaggle/input/**/playground-series-s6e12/train.csv", recursive=True)
        assert len(hits) == 1, "Add the competition playground-series-s6e12 as notebook input"
        a.data = os.path.dirname(hits[0])
    train, test = pd.read_csv(f"{a.data}/train.csv"), pd.read_csv(f"{a.data}/test.csv")
    assert set(train.attrition) == {"Yes", "No"}
    y, ids = (train.attrition == "Yes").to_numpy(int), train.id.to_numpy()
    fold = np.empty(len(y), int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        fold[va] = f
    digest = split_digest(ids, fold, y)
    assert a.any_data or digest == DIGEST, f"split differs from the A-series: {digest}"
    old = {}
    if a.ref or glob.glob("/kaggle/input/**/x01_oof_blend.csv", recursive=True):
        old = load_ref(a.ref, ids, fold, y)
    X, Xt, num, cat = encode(train, test)
    p, pt, info = run(X, y, Xt, num, cat, fold, a.seed, a.out, digest)
    res = dict(experiment=NAME, seed=a.seed, split_digest=digest, **summarize(y, fold, p, old), folds=info, submitted=False,
               minutes=round((time.time() - t0) / 60, 1))
    pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=p)).to_csv(f"{a.out}/{NAME}_oof.csv", index=False)
    pd.DataFrame(dict(id=test.id, attrition=pt)).to_csv(f"{a.out}/{NAME}_test.csv", index=False)
    with open(f"{a.out}/{NAME}_result.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("MODEL_RESULT=" + json.dumps(res), flush=True)


# ---- model x09 ----
"""X-09: X-01 lgb_te plus target encodings of interaction pairs selected inside the fitted rows."""
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

NAME = "x09_pair_te"
PIP = []
KS = (0, 15, 40)


def rank_pairs(codes, y, p, top, max_cells=10000):
    codes = np.asarray(codes)
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    n, d = codes.shape

    g_rows = y - p
    h_rows = p * (1.0 - p)

    # Codes are small non-negative integers; possible cell count is capped.
    cards = [int(codes[:, j].max()) + 1 for j in range(d)]
    out = []

    for i in range(d):
        ni = cards[i]
        if ni <= 1:
            continue
        ci = codes[:, i].astype(np.int64, copy=False)

        for j in range(i + 1, d):
            nj = cards[j]
            if nj <= 1:
                continue
            if ni * nj > max_cells:
                continue

            cj = codes[:, j].astype(np.int64, copy=False)
            idx = ci * nj + cj

            # g and h per cell
            G = np.bincount(idx, weights=g_rows, minlength=ni * nj).reshape(ni, nj)
            H = np.bincount(idx, weights=h_rows, minlength=ni * nj).reshape(ni, nj)

            # Cells with zero binomial information cannot enter the score.
            active = H > 1e-12
            m_obs = int(active.sum())
            if m_obs == 0:
                continue

            G = np.where(active, G, 0.0)
            H = np.where(active, H, 0.0)

            # Rank of the row+column nuisance design on the observed support.
            rr, cc = np.nonzero(active)
            nr = np.unique(rr).size
            nc = np.unique(cc).size

            parent = np.arange(ni + nj, dtype=np.int64)

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            comps = nr + nc
            for r0, c0 in zip(rr.tolist(), cc.tolist()):
                a = find(r0)
                b = find(ni + c0)
                if a != b:
                    parent[b] = a
                    comps -= 1

            df = m_obs - nr - nc + comps
            if df <= 0:
                continue

            # Weighted fit of G_c = H_c * (alpha_row + beta_col), i.e.
            # least squares in the score metric sum (G-H(alpha+beta))^2/H.
            den_r = H.sum(axis=1)
            den_c = H.sum(axis=0)
            alpha = np.zeros(ni, dtype=np.float64)
            beta = np.zeros(nj, dtype=np.float64)

            for _ in range(50):
                old_a = alpha.copy()
                old_b = beta.copy()

                num_r = G.sum(axis=1) - H.dot(beta)
                alpha = np.zeros_like(alpha)
                np.divide(num_r, den_r, out=alpha, where=den_r > 0)

                num_c = G.sum(axis=0) - H.T.dot(alpha)
                beta = np.zeros_like(beta)
                np.divide(num_c, den_c, out=beta, where=den_c > 0)

                scale = 1.0 + max(
                    np.max(np.abs(alpha)) if ni else 0.0,
                    np.max(np.abs(beta)) if nj else 0.0,
                )
                change = max(
                    np.max(np.abs(alpha - old_a)) if ni else 0.0,
                    np.max(np.abs(beta - old_b)) if nj else 0.0,
                )
                if change <= 1e-12 * scale:
                    break

            fitted = H * (alpha[:, None] + beta[None, :])
            resid = np.where(active, G - fitted, 0.0)
            S = float(np.sum(np.where(active, resid * resid / np.where(active, H, 1.0), 0.0)))

            # Chi-square score statistic standardized to a comparable z scale.
            z = (S - df) / np.sqrt(2.0 * df)
            out.append((i, j, float(z)))

    out.sort(key=lambda t: t[2], reverse=True)
    return out[:top]


def _te(x, y, m):
    v, inv = np.unique(x, return_inverse=True)
    n, s, pr = np.bincount(inv), np.bincount(inv, weights=y), y.mean()
    p = (s + m * pr) / (n + m)
    lo, base = np.log(p / (1 - p)), np.log(pr / (1 - pr))

    def f(z):
        i = np.minimum(np.searchsorted(v, z), len(v) - 1)
        return np.where(v[i] == z, lo[i], base).astype(np.float32)
    return f


def _encode(C, y, others, m, seed):
    """Cross-fitted encodings for the fitted rows, full tables for all other rows."""
    tr, outs = np.empty(C.shape, np.float32), [np.empty(O.shape, np.float32) for O in others]
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(C, y):
        for j in range(C.shape[1]):
            tr[b, j] = _te(C[a, j], y[a], m)(C[b, j])
    for j in range(C.shape[1]):
        f = _te(C[:, j], y, m)
        for O, o in zip(others, outs):
            o[:, j] = f(O[:, j])
    return tr, outs


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    M = [Xv] + others
    ti, tm = _encode(Xi, yi, M, 20.0, seed + 11)
    edges = {j: np.unique(np.quantile(Xi[:, j], np.linspace(0, 1, 17)[1:-1])) for j in num}
    B = [np.stack([np.searchsorted(edges[j], X[:, j], side="right") if j in edges else X[:, j].astype(int) + 1
                   for j in range(X.shape[1])], 1) for X in [Xi] + M]
    add = LogisticRegression(C=1.0, max_iter=200).fit(ti, yi)
    p = np.clip(add.predict_proba(ti)[:, 1], 1e-6, 1 - 1e-6)
    pairs = [t[:2] for t in rank_pairs(B[0], yi, p, max(KS))]
    P = [np.stack([b[:, i] * 1000 + b[:, j] for i, j in pairs], 1) for b in B]
    qi, qm = _encode(P[0], yi, P[1:], 50.0, seed + 12)
    par = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=15, max_depth=4, bagging_fraction=0.8,
               bagging_freq=1, feature_fraction=0.6, lambda_l2=5.0, seed=seed, verbose=-1)
    best = None
    for K in KS:
        Z = [np.hstack([X, t, q[:, :K]]).astype(np.float32) for X, t, q in zip([Xi] + M, [ti] + tm, [qi] + qm)]
        d = lgb.Dataset(Z[0], yi, categorical_feature=cat)
        m = lgb.train(par, d, 2500, valid_sets=[lgb.Dataset(Z[1], yv, reference=d)], callbacks=[lgb.early_stopping(100, verbose=False)])
        s = auc(yv, m.predict(Z[1]))
        if best is None or s > best[0]:
            best = (s, K, m.best_iteration, [m.predict(z) for z in Z[2:]])
    return best[3], dict(K=best[1], best_iteration=best[2], pairs=" ".join(f"{i}x{j}" for i, j in pairs[:12]))


if __name__ == "__main__":
    main()
