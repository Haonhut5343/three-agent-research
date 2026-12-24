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
CODE = "2a4703a256b9"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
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


# ---- model x12 ----
import lightgbm as lgb

NAME = "X12_LinTE"
PIP = []


def _x12_map(cnt, pos, prior, alpha):
    cnt = np.asarray(cnt, dtype=np.float64)
    p = (np.asarray(pos, dtype=np.float64) + alpha * prior) / (cnt + alpha)
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return np.log(p / (1.0 - p))


def _x12_apply(x, uniq, mapping, fallback):
    if len(uniq) == 0:
        return np.full(x.shape[0], fallback, dtype=np.float64)
    idx = np.searchsorted(uniq, x)
    ok = idx < len(uniq)
    idx2 = np.minimum(idx, len(uniq) - 1)
    match = ok & (uniq[idx2] == x)
    out = np.full(x.shape[0], fallback, dtype=np.float64)
    if np.any(match):
        out[match] = mapping[idx2[match]]
    return out


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    Xi = np.asarray(Xi, dtype=np.float64)
    Xv = np.asarray(Xv, dtype=np.float64)
    others = [np.asarray(o, dtype=np.float64) for o in others]
    y = np.asarray(yi, dtype=np.float64).reshape(-1)
    yv = np.asarray(yv, dtype=np.float64).reshape(-1)

    n, d = Xi.shape
    num_cols = [int(c) for c in num]
    cat_set = set(int(c) for c in cat)
    n_total = d + len(num_cols)

    prior = float(np.clip(y.mean(), 1e-5, 1.0 - 1e-5))
    prior_logit = float(np.log(prior / (1.0 - prior)))
    alpha = 20.0
    seed = int(seed)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_id = np.empty(n, dtype=np.int8)
    for k, (_, va) in enumerate(skf.split(np.zeros(n), y)):
        fold_id[va] = k
    fold_idx = [np.flatnonzero(fold_id == k) for k in range(5)]

    Xtr = np.empty((n, n_total), dtype=np.float32)
    Xva = np.empty((Xv.shape[0], n_total), dtype=np.float32)
    Xoth = [np.empty((o.shape[0], n_total), dtype=np.float32) for o in others]

    for j in range(d):
        uniq, codes = np.unique(Xi[:, j], return_inverse=True)
        K = len(uniq)
        cnt = np.bincount(codes, minlength=K)
        pos = np.bincount(codes, weights=y, minlength=K)
        full_map = _x12_map(cnt, pos, prior, alpha)

        bad = -1
        if j in cat_set:
            b = np.where(uniq == -1.0)[0]
            if b.size:
                bad = int(b[0])
                full_map[bad] = prior_logit

        for k, idx in enumerate(fold_idx):
            cc = np.bincount(codes[idx], minlength=K)
            pp = np.bincount(codes[idx], weights=y[idx], minlength=K)
            fold_map = _x12_map(cnt - cc, pos - pp, prior, alpha)
            if bad >= 0:
                fold_map[bad] = prior_logit
            Xtr[idx, j] = fold_map[codes[idx]]

        Xva[:, j] = _x12_apply(Xv[:, j], uniq, full_map, prior_logit)
        for arr, out in zip(others, Xoth):
            out[:, j] = _x12_apply(arr[:, j], uniq, full_map, prior_logit)

    Xtr[:, d:] = Xi[:, num_cols]
    Xva[:, d:] = Xv[:, num_cols]
    for arr, out in zip(others, Xoth):
        out[:, d:] = arr[:, num_cols]

    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": 0.02,
        "num_leaves": 8,
        "max_depth": 3,
        "min_data_in_leaf": 500,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 5.0,
        "linear_tree": True,
        "linear_lambda": 20.0,
        "max_bin": 127,
        "num_threads": 4,
        "force_col_wise": True,
        "verbosity": -1,
        "seed": seed,
        "bagging_seed": seed + 1,
        "feature_fraction_seed": seed + 2,
    }

    dtrain = lgb.Dataset(Xtr, label=y, free_raw_data=True)
    dvalid = lgb.Dataset(Xva, label=yv, reference=dtrain, free_raw_data=True)
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=4000,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(200, verbose=False)],
    )

    best_iter = int(booster.best_iteration)
    if best_iter <= 0:
        best_iter = int(booster.current_iteration())

    preds = []
    for Xo in Xoth:
        p = booster.predict(Xo, num_iteration=best_iter)
        preds.append(np.asarray(p, dtype=np.float64).reshape(-1))

    info = {
        "best_iteration": best_iter,
        "n_features": int(n_total),
        "nested_folds": 5,
        "linear_lambda": 20.0,
    }
    return preds, info


NAME += "_b5"


if __name__ == "__main__":
    main()
