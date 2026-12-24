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
CODE = "48c8e37ef1e0"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
BAGS = 5  # build_kernel.py sets 5 for bagged kernels: 5 inner splits per outer fold, probabilities averaged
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
        rows, pvas, ptes = [], [], []
        for b in range(BAGS):
            i, v = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=2000 + f + 100 * b).split(tr, y[tr]))
            i, v = tr[i], tr[v]
            path, key = f"{out}/{NAME}_s{seed}_fold{f}_bag{b}.npz", f"{digest}-{CODE}-{seed}-{len(Xt)}"
            if os.path.exists(path) and str(np.load(path)["key"]) == key:
                z = np.load(path)
                p1, p2, row = z["pva"], z["pte"], json.loads(str(z["row"]))
            else:
                t0 = time.time()
                (p1, p2), extra = fit_predict(X[i].copy(), y[i].copy(), X[v].copy(), y[v].copy(), [X[va].copy(), Xt.copy()], list(num), list(cat), seed + f + 100 * b)
                assert len(p1) == len(va) and len(p2) == len(Xt) and np.isfinite(p1).all() and np.isfinite(p2).all()
                row = dict(auc=round(auc(y[va], p1), 6), sec=round(time.time() - t0, 1),
                           info={k: (u if isinstance(u, (int, float, str)) else str(u)[:80]) for k, u in extra.items()})
                np.savez_compressed(path, pva=p1, pte=p2, row=json.dumps(row), key=key)
            print(json.dumps(dict(fold=int(f), bag=b, **row)), flush=True)
            rows.append(row); pvas.append(p1); ptes.append(p2)
        pva, pte = np.mean(pvas, 0), np.mean(ptes, 0)
        row = dict(fold=int(f), **rows[0]) if BAGS == 1 else dict(fold=int(f), auc=round(auc(y[va], pva), 6), bag_auc=[q["auc"] for q in rows],
                   sec=round(sum(q["sec"] for q in rows), 1), info=[q["info"] for q in rows])
        oof[va] = pva
        test += pte / len(fold_list)
        info.append(row)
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


# ---- model x05 ----
import numpy as np
import xgboost as xgb

NAME = "xgb_hist_te"
PIP = []
_SENT = -9223372036854775807


def _key_col(X, c, is_cat):
    v = X[:, c]
    if is_cat:
        k = np.rint(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)).astype(np.int64)
    else:
        k = np.rint(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) * 10.0).astype(np.int64)
    k[~np.isfinite(v)] = _SENT
    return k


def _pair_key(X, c1, c2, edges):
    v1 = np.nan_to_num(X[:, c1], nan=-1e300, posinf=1e300, neginf=-1e300)
    v2 = np.nan_to_num(X[:, c2], nan=-1e300, posinf=1e300, neginf=-1e300)
    b1 = np.searchsorted(edges[c1], v1, side="right").astype(np.int64)
    b2 = np.searchsorted(edges[c2], v2, side="right").astype(np.int64)
    return b1 * 32 + b2


def _codes(uniq, k):
    m = uniq.size
    idx = np.searchsorted(uniq, k)
    np.clip(idx, 0, m, out=idx)
    ok = idx < m
    ok[ok] = uniq[idx[ok]] == k[ok]
    idx[~ok] = m
    return idx


def _logits(cnt, pos, prior, code):
    c = cnt[code].astype(np.float64, copy=False)
    p = pos[code].astype(np.float64, copy=False)
    out = np.empty((code.size, 2), dtype=np.float32)
    for i, a in enumerate((20.0, 200.0)):
        out[:, i] = np.log((p + prior * a) / (c - p + (1.0 - prior) * a))
    return out


def _base(X, num, step_cols):
    parts = [X.astype(np.float32, copy=True)]
    V = X[:, num]
    w = (np.isfinite(V) & (np.abs(V - np.rint(V)) < 1e-6)).sum(axis=1).astype(np.float32)
    parts.append(w[:, None])
    for c in step_cols:
        v = X[:, c]
        w = (np.isfinite(v) & (np.abs(v - np.rint(v)) < 1e-6)).astype(np.float32)
        d = (np.rint(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) * 10.0).astype(np.int64) % 10).astype(np.float32)
        parts.append(w[:, None])
        parts.append(d[:, None])
    return np.hstack(parts).astype(np.float32, copy=False)


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    num = [int(c) for c in num]
    cat = [int(c) for c in cat]
    cat_set = set(cat)
    yi = np.asarray(yi, dtype=np.float64).ravel()
    yv = np.asarray(yv, dtype=np.float64).ravel()
    n = Xi.shape[0]

    step_cols = []
    for c in num:
        v = Xi[:, c]
        v = v[np.isfinite(v)]
        if v.size and np.mean(np.abs(v * 10.0 - np.rint(v * 10.0)) < 1e-6) >= 0.98:
            step_cols.append(c)

    pair_pos = [(0, 2), (1, 2), (5, 6), (13, 14), (15, 16), (17, 18), (10, 11)]
    pair_specs = []
    for a, b in pair_pos:
        if a < len(num) and b < len(num) and num[a] != num[b]:
            pair_specs.append((num[a], num[b]))

    need = set()
    for a, b in pair_specs:
        need.add(a)
        need.add(b)
    edges = {}
    qs = np.linspace(0, 1, 9)[1:-1]
    for c in need:
        v = Xi[:, c]
        v = v[np.isfinite(v)]
        edges[c] = np.unique(np.quantile(v, qs)) if v.size else np.array([], dtype=np.float64)

    specs = [("c", c) for c in range(Xi.shape[1])] + [("p", a, b) for a, b in pair_specs]

    Btr = _base(Xi, num, step_cols)
    Bva = _base(Xv, num, step_cols)
    Bots = [_base(O, num, step_cols) for O in others]
    bd = Btr.shape[1]
    nf = len(specs)
    F = bd + 2 * nf

    Ztr = np.empty((n, F), dtype=np.float32)
    Ztr[:, :bd] = Btr
    Zva = np.empty((Xv.shape[0], F), dtype=np.float32)
    Zva[:, :bd] = Bva
    Zots = [np.empty((O.shape[0], F), dtype=np.float32) for O in others]
    for zi, Bo in zip(Zots, Bots):
        zi[:, :bd] = Bo
    del Btr, Bva, Bots

    rng = np.random.default_rng(int(seed))
    fold = np.empty(n, dtype=np.int8)
    fold[rng.permutation(n)] = (np.arange(n, dtype=np.int64) % 5).astype(np.int8)
    full_prior = (yi.sum() + 1.0) / (n + 2.0)

    for j, s in enumerate(specs):
        if s[0] == "c":
            c = s[1]
            iscat = c in cat_set
            kt = _key_col(Xi, c, iscat)
            kv = _key_col(Xv, c, iscat)
            kfun = lambda O, c=c, iscat=iscat: _key_col(O, c, iscat)
        else:
            a, b = s[1], s[2]
            kt = _pair_key(Xi, a, b, edges)
            kv = _pair_key(Xv, a, b, edges)
            kfun = lambda O, a=a, b=b: _pair_key(O, a, b, edges)

        uniq, inv = np.unique(kt, return_inverse=True)
        m = uniq.size
        te = np.empty((n, 2), dtype=np.float32)
        for f in range(5):
            tr = fold != f
            va = ~tr
            ys = yi[tr]
            pr = (ys.sum() + 1.0) / (ys.size + 2.0)
            cnt = np.bincount(inv[tr], minlength=m + 1)
            pos = np.bincount(inv[tr], weights=ys, minlength=m + 1)
            te[va] = _logits(cnt, pos, pr, inv[va])

        off = bd + 2 * j
        Ztr[:, off:off + 2] = te
        cnt = np.bincount(inv, minlength=m + 1)
        pos = np.bincount(inv, weights=yi, minlength=m + 1)
        Zva[:, off:off + 2] = _logits(cnt, pos, full_prior, _codes(uniq, kv))
        for oi, O in enumerate(others):
            ko = kfun(O)
            Zots[oi][:, off:off + 2] = _logits(cnt, pos, full_prior, _codes(uniq, ko))

    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "max_depth": 3,
        "eta": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "min_child_weight": 20.0,
        "lambda": 2.0,
        "max_bin": 128,
        "nthread": 4,
        "seed": int(seed),
        "verbosity": 0,
    }
    dtr = xgb.DMatrix(Ztr, label=yi, nthread=4)
    dva = xgb.DMatrix(Zva, label=yv, nthread=4)
    bst = xgb.train(
        params,
        dtr,
        num_boost_round=1200,
        evals=[(dva, "v")],
        early_stopping_rounds=40,
        verbose_eval=False,
    )
    bi = int(getattr(bst, "best_iteration", 1199))
    preds = []
    for Z in Zots:
        do = xgb.DMatrix(Z, nthread=4)
        preds.append(bst.predict(do, iteration_range=(0, bi + 1)))
    return preds, {"best_iteration": bi}


NAME += "_b5"


if __name__ == "__main__":
    main()
