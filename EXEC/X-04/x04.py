"""X-04: does replacing and widening the tree members beat the A-004 tree blend B?

Self-contained Kaggle script (GPU used by CatBoost only). Helpers are copied unchanged from EXEC/X-01/x01.py.
Model settings come from D1-103, model code from D2-104, both reviewed. New arms, fixed settings, no search:
  l2  LightGBM extra_trees, 31 leaves     c2  CatBoost raw, Bernoulli     h1  HGB without the 500 cap
Kept from A-004: lgbm_shallow and catboost_raw. Dropped: catboost_token (lost 5/5) and capped HGB.
  B5 = rank mean of l2, c2, h1, lgbm_shallow, catboost_raw, equal weights
PRIMARY test: B5 - B. Needs the A-004 kernel output attached as an input. No submission.
"""
import argparse, glob, hashlib, json, os, time
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

DIGEST = "6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67"  # reported by A-003
ARMS = ["l2", "c2", "h1"]
KEEP = ["lgbm_shallow", "catboost_raw"]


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


def _cat_frame(X, cat):
    d = pd.DataFrame(np.asarray(X, dtype=np.float64))
    for j in cat:
        d[j] = d[j].map(lambda v: str(int(v)) if np.isfinite(v) else "nan")
    return d

def _hgb_x(X, cat):
    Z = np.asarray(X, dtype=np.float64).copy()
    for j in cat:
        Z[Z[:, j] < 0, j] = np.nan
    return Z

def fit_arm(name, Xi, yi, Xv, yv, cat, seed):
    cat = list(cat)
    if name == "l2":
        p = dict(objective="binary", metric="auc", extra_trees=True,
                 num_leaves=31, max_depth=6, learning_rate=0.03,
                 feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1,
                 lambda_l2=10.0, seed=seed, verbose=-1)
        dtr = lgb.Dataset(Xi, yi, categorical_feature=cat, free_raw_data=True)
        dva = lgb.Dataset(Xv, yv, reference=dtr)
        m = lgb.train(p, dtr, num_boost_round=2500, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        return lambda Z: m.predict(Z)

    if name == "c2":
        Xit, Xvt = _cat_frame(Xi, cat), _cat_frame(Xv, cat)
        for task in ("GPU", "CPU"):
            try:
                model = CatBoostClassifier(
                    iterations=1600, depth=6, learning_rate=0.05,
                    l2_leaf_reg=3.0, subsample=0.8, bootstrap_type="Bernoulli",
                    max_ctr_complexity=2, loss_function="Logloss", eval_metric="AUC",
                    cat_features=cat, random_seed=seed, task_type=task,
                    verbose=False, allow_writing_files=False)
                model.fit(Xit, yi, eval_set=(Xvt, yv),
                          early_stopping_rounds=100, use_best_model=True)
                break
            except Exception as e:
                if task == "CPU":
                    raise
                print("CatBoost GPU not used:", str(e)[:120], flush=True)
        return lambda Z: model.predict_proba(_cat_frame(Z, cat))[:, 1]

    if name == "h1":
        m = HistGradientBoostingClassifier(
            max_iter=1500, learning_rate=0.05, max_depth=3, max_leaf_nodes=15,
            l2_regularization=1.0, categorical_features=cat,
            early_stopping=True, validation_fraction=0.1, random_state=seed)
        m.fit(_hgb_x(Xi, cat), yi)
        return lambda Z: m.predict_proba(_hgb_x(Z, cat))[:, 1]

    raise ValueError(f"unknown arm: {name}")


def load_a004(folder, ids, fold, y, test_ids):
    """Private A-004 predictions, accepted only when ids, folds and labels match this run."""
    if folder is None:
        hits = glob.glob("/kaggle/input/**/a004_oof_B.csv", recursive=True)
        assert len(hits) == 1, "Attach the output of the A-004 kernel"
        folder = os.path.dirname(hits[0])
    oof, test = {}, {}
    for k in KEEP + ["B"]:
        d = pd.read_csv(f"{folder}/a004_oof_{k}.csv").set_index("id").loc[ids]
        assert len(d) == len(ids) and (d.fold.to_numpy() == fold).all() and (d.y.to_numpy() == y).all(), k
        oof[k] = d.p_yes.to_numpy()
        test[k] = pd.read_csv(f"{folder}/a004_test_{k}.csv").set_index("id").loc[test_ids].attrition.to_numpy()
    return oof, test


def run(X, y, Xt, cat, fold, log=print, fold_list=range(5)):
    oof, test, info = {a: np.full(len(y), np.nan) for a in ARMS}, {a: np.zeros(len(Xt)) for a in ARMS}, []
    for f in fold_list:
        tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        i, v = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=2000 + f).split(tr, y[tr]))
        i, v = tr[i], tr[v]
        row = dict(fold=int(f), auc={}, sec={})
        for a in ARMS:
            t0 = time.time()
            # h1 makes its own early-stopping split, so it gets all outer training rows
            fit = (X[tr], y[tr]) if a == "h1" else (X[i], y[i])
            pred = fit_arm(a, *fit, X[v], y[v], cat, 1001)
            oof[a][va] = pred(X[va])
            test[a] += pred(Xt) / len(fold_list)
            row["auc"][a], row["sec"][a] = round(auc(y[va], oof[a][va]), 6), round(time.time() - t0, 1)
        info.append(row)
        log(json.dumps(row), flush=True)
    return oof, test, info


def summarize(y, fold, oof, test, old, oldt):
    five = lambda new, kept: np.mean([rank01(new[a]) for a in ARMS] + [rank01(kept[k]) for k in KEEP], 0)
    test = dict(test, B5=five(test, oldt))
    oof = dict(oof, B5=five(oof, old))
    s = dict(old, **oof)
    comp = {f"{a}-{b}": compare(y, fold, s[a], s[b]) for a, b in
            (("B5", "B"), ("l2", "lgbm_shallow"), ("c2", "catboost_raw"), ("h1", "B"))}
    corr = {f"{a}~B": float(np.corrcoef(rank01(s[a]), rank01(s["B"]))[0, 1]) for a in ARMS + ["B5"]}
    return oof, test, dict(primary="B5-B", oof_auc={k: auc(y, v) for k, v in s.items()}, comparisons=comp, spearman=corr)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--a004"); ap.add_argument("--out", default=".")
    ap.add_argument("--any-data", action="store_true", help="tests only: skip the official split check")
    ap.add_argument("--one-fold", action="store_true", help="timing only: fold 0, no result files")
    a = ap.parse_args()
    t0 = time.time()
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
    old, oldt = load_a004(a.a004, ids, fold, y, test.id.to_numpy())
    X, Xt, num, cat = encode(train, test)
    oof, tst, info = run(X, y, Xt, cat, fold, fold_list=[0] if a.one_fold else range(5))
    if a.one_fold:
        return
    oof, tst, res = summarize(y, fold, oof, tst, old, oldt)
    res = dict(experiment="X-04", split_digest=digest, **res, folds=info, submitted=False,
               minutes=round((time.time() - t0) / 60, 1))
    for k in oof:  # private files: keep them on Kaggle, never in Git
        pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=oof[k])).to_csv(f"{a.out}/x04_oof_{k}.csv", index=False)
        pd.DataFrame(dict(id=test.id, attrition=tst[k])).to_csv(f"{a.out}/x04_test_{k}.csv", index=False)
    with open(f"{a.out}/x04_result.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("X04_RESULT=" + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
