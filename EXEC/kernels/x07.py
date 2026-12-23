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
CODE = "e12a7a1ef997"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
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


# ---- model x07 ----
import numpy as np
from sklearn.linear_model import LogisticRegression

NAME = "X07_LLR_LOGIT"
PIP = []

NB = 12
NF = 5
M_SINGLE = 20.0
M_PAIR = 50.0

def _llr(c1, c0, n1, n0, m):
    n1 = float(n1)
    n0 = float(n0)
    n = n1 + n0
    if n <= 0.0 or n1 <= 0.0 or n0 <= 0.0:
        return np.zeros_like(c1, dtype=np.float32)
    prior1 = n1 / n
    prior0 = n0 / n
    num = c1 + m * prior1
    den = c0 + m * prior0
    out = np.log(np.maximum(num, 1e-12) / np.maximum(den, 1e-12)) - np.log(n1 / n0)
    return out.astype(np.float32)

def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    # No early stopping here, so the inner validation rows join the fit (review D1-111).
    Xi, yi = np.vstack([Xi, Xv]), np.concatenate([yi, yv])
    Xi = np.asarray(Xi, dtype=np.float64)
    Xv = np.asarray(Xv, dtype=np.float64)
    Xs = [Xi, Xv] + [np.asarray(o, dtype=np.float64) for o in others]
    y = np.asarray(yi).astype(np.int8)
    n, d = Xi.shape
    mlen = len(Xs)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    fold = np.empty(n, np.int8)
    fold[perm] = (np.arange(n) % NF).astype(np.int8)
    val_idx = [np.where(fold == f)[0] for f in range(NF)]
    tr_idx = [np.where(fold != f)[0] for f in range(NF)]
    ytr = [y[idx] for idx in tr_idx]
    n1f = [int(yy.sum()) for yy in ytr]
    n0f = [len(yy) - n1f[f] for f, yy in enumerate(ytr)]
    n1 = int(y.sum())
    n0 = n - n1

    cat_set = set(cat)
    co = [[None] * d for _ in range(mlen)]
    ex = [[None] * d for _ in range(mlen)]
    Ks = [0] * d
    B = [0] * d

    for c in range(d):
        x = Xi[:, c]
        uniq, inv = np.unique(x, return_inverse=True)
        K = len(uniq)
        Ks[c] = K
        ex[0][c] = inv.astype(np.int32)
        for mi in range(1, mlen):
            v = Xs[mi][:, c]
            pos = np.searchsorted(uniq, v)
            posc = np.minimum(pos, len(uniq) - 1)
            ok = (pos < len(uniq)) & (uniq[posc] == v)
            ex[mi][c] = np.where(ok, pos, -1).astype(np.int32)

        if c in cat_set:
            B[c] = K + 1
            cdtype = np.int8 if B[c] <= 127 else (np.int16 if B[c] <= 32767 else np.int32)
            co[0][c] = ex[0][c].astype(cdtype)
            for mi in range(1, mlen):
                e = ex[mi][c]
                co[mi][c] = np.where(e >= 0, e, K).astype(cdtype)
        else:
            q = np.quantile(x, np.linspace(0, 1, NB + 1)[1:-1])
            edges = np.unique(q)
            B[c] = len(edges) + 1
            cdtype = np.int8 if B[c] <= 127 else (np.int16 if B[c] <= 32767 else np.int32)
            for mi in range(mlen):
                co[mi][c] = np.digitize(Xs[mi][:, c], edges).astype(cdtype)

    npair = d * (d - 1) // 2
    F = [np.zeros((X.shape[0], 2 * d + npair), dtype=np.float32) for X in Xs]

    # Exact-value single-column LLRs, cross-fitted for Xi and full-Xi tables elsewhere.
    for c in range(d):
        K = Ks[c]
        ids0 = ex[0][c]
        for f in range(NF):
            tr = tr_idx[f]
            va = val_idx[f]
            yy = ytr[f]
            ids = ids0[tr]
            c1 = np.bincount(ids[yy == 1], minlength=K)
            c0 = np.bincount(ids[yy == 0], minlength=K)
            tab = _llr(c1, c0, n1f[f], n0f[f], M_SINGLE)
            v = tab[ids0[va]]
            F[0][va, c] = v
            F[0][va, d + c] = v * v
        c1 = np.bincount(ids0[y == 1], minlength=K)
        c0 = np.bincount(ids0[y == 0], minlength=K)
        tab = _llr(c1, c0, n1, n0, M_SINGLE)
        for mi in range(1, mlen):
            ids = ex[mi][c]
            v = np.where(ids >= 0, tab[np.maximum(ids, 0)], 0.0).astype(np.float32)
            F[mi][:, c] = v
            F[mi][:, d + c] = v * v

    # Coarse-bin single-column LLR tables for pair residualization.
    cs = [[None] * d for _ in range(NF)]
    csf = [None] * d
    for c in range(d):
        b0 = co[0][c]
        Bc = B[c]
        for f in range(NF):
            tr = tr_idx[f]
            yy = ytr[f]
            b = b0[tr]
            c1 = np.bincount(b[yy == 1], minlength=Bc)
            c0 = np.bincount(b[yy == 0], minlength=Bc)
            cs[f][c] = _llr(c1, c0, n1f[f], n0f[f], M_SINGLE)
        c1 = np.bincount(b0[y == 1], minlength=Bc)
        c0 = np.bincount(b0[y == 0], minlength=Bc)
        csf[c] = _llr(c1, c0, n1, n0, M_SINGLE)

    # Pair LLR residuals on coarse bins: joint LLR minus the two coarse single terms.
    col = 2 * d
    for i in range(d):
        Bi = B[i]
        bi0 = co[0][i].astype(np.int32)
        for j in range(i + 1, d):
            Bj = B[j]
            bj0 = co[0][j]
            key0 = bi0 * Bj + bj0
            size = Bi * Bj
            for f in range(NF):
                tr = tr_idx[f]
                va = val_idx[f]
                yy = ytr[f]
                kk = key0[tr]
                c1 = np.bincount(kk[yy == 1], minlength=size)
                c0 = np.bincount(kk[yy == 0], minlength=size)
                jt = _llr(c1, c0, n1f[f], n0f[f], M_PAIR)
                res = jt[key0[va]] - cs[f][i][co[0][i][va]] - cs[f][j][co[0][j][va]]
                F[0][va, col] = res.astype(np.float32)
            c1 = np.bincount(key0[y == 1], minlength=size)
            c0 = np.bincount(key0[y == 0], minlength=size)
            jt = _llr(c1, c0, n1, n0, M_PAIR)
            for mi in range(1, mlen):
                bi = co[mi][i]
                bj = co[mi][j]
                key = bi.astype(np.int32) * Bj + bj
                res = jt[key] - csf[i][bi] - csf[j][bj]
                F[mi][:, col] = res.astype(np.float32)
            col += 1

    mu = F[0].mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = F[0].std(axis=0, dtype=np.float64).astype(np.float32)
    sd[sd < 1e-6] = 1.0
    for mi in range(mlen):
        F[mi] -= mu
        F[mi] /= sd

    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=150, tol=1e-4)
    clf.fit(F[0], y)
    probs = [clf.predict_proba(F[mi])[:, 1] for mi in range(2, mlen)]
    info = {"n_iter": int(clf.n_iter_[0]), "n_features": int(F[0].shape[1])}
    return probs, info


if __name__ == "__main__":
    main()
