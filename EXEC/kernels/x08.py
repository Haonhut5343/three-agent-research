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
CODE = "3ab55699d5a6"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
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


# ---- model x08 ----
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

NAME = "X-08-rank"
PIP = []
_BINS = 256
_TEMP = 1.0


def _sig(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def _smooth_hist(h):
    cs = np.concatenate(([0.0], np.cumsum(h)))
    j = np.arange(_BINS)
    lo = np.maximum(j - 2, 0)
    hi = np.minimum(j + 3, _BINS)
    out = (cs[hi] - cs[lo]) / (hi - lo)
    out += (float(h.sum()) + 1.0) * 1e-9
    return out / out.sum()


def _rank_objective(preds, train_data):
    s = np.asarray(preds, dtype=np.float64).ravel()
    y = np.asarray(train_data.get_label())
    pos = y > 0.5
    npos = int(pos.sum())
    nneg = int(s.size - npos)
    if npos < 2 or nneg < 2:
        p = _sig(s)
        return p - y, np.maximum(p * (1.0 - p), 1e-6)

    lo = float(np.min(s))
    hi = float(np.max(s))
    if hi - lo < 1e-8:
        lo -= 1.0
        hi += 1.0
    else:
        pad = 1e-6 * (hi - lo)
        lo -= pad
        hi += pad

    width = (hi - lo) / _BINS
    bi = np.clip(((s - lo) / width).astype(np.int64), 0, _BINS - 1)
    hp = np.bincount(bi[pos], minlength=_BINS).astype(np.float64)
    hn = np.bincount(bi[~pos], minlength=_BINS).astype(np.float64)
    pp = _smooth_hist(hp)
    pn = _smooth_hist(hn)

    centers = lo + (np.arange(_BINS, dtype=np.float64) + 0.5) * width
    diff = (centers[None, :] - centers[:, None]) / _TEMP
    sig = _sig(diff)
    hmat = sig * (1.0 - sig)

    e_neg = sig.dot(pn)
    h_neg = hmat.dot(pn)
    e_pos = 1.0 - sig.dot(pp)
    h_pos = hmat.dot(pp)

    n = float(s.size)
    wp = nneg / n
    wn = npos / n
    gp_bin = wp * e_neg
    hp_bin = wp * h_neg
    gn_bin = wn * e_pos
    hn_bin = wn * h_pos

    g = np.empty_like(s)
    h = np.empty_like(s)
    ip = bi[pos]
    ineg = bi[~pos]
    g[pos] = -gp_bin[ip]
    h[pos] = hp_bin[ip]
    g[~pos] = gn_bin[ineg]
    h[~pos] = hn_bin[ineg]
    return g, np.maximum(h, 1e-6)


def _raw_to_prob(x):
    return _sig(np.asarray(x, dtype=np.float64))


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    cats = [int(c) for c in cat]
    dtrain = lgb.Dataset(
        Xi, label=yi, categorical_feature=cats, free_raw_data=False
    )
    dvalid = lgb.Dataset(
        Xv, label=yv, reference=dtrain, categorical_feature=cats, free_raw_data=False
    )

    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 80,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "verbosity": -1,
        "deterministic": True,
        "force_row_wise": True,
        "seed": int(seed),
        "bagging_seed": int(seed) + 1,
        "feature_fraction_seed": int(seed) + 2,
        "data_random_seed": int(seed) + 3,
    }

    base = lgb.train(
        params,
        dtrain,
        num_boost_round=3000,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)],
    )
    best_iter = max(1, int(base.best_iteration))
    base_best = lgb.Booster(
        model_str=base.model_to_string(num_iteration=best_iter)
    )
    base_v = base_best.predict(Xv, raw_score=True, num_iteration=best_iter)
    base_auc = float(roc_auc_score(yv, base_v))

    rparams = dict(params)
    rparams.update({
        "objective": _rank_objective,
        "learning_rate": 0.01,
        "boost_from_average": False,
        "seed": int(seed) + 101,
        "bagging_seed": int(seed) + 102,
        "feature_fraction_seed": int(seed) + 103,
    })
    refined = lgb.train(
        rparams,
        dtrain,
        num_boost_round=300,
        init_model=base_best,
    )
    n_ref_trees = int(refined.num_trees())
    refined_v = refined.predict(Xv, raw_score=True, num_iteration=n_ref_trees)
    refined_auc = float(roc_auc_score(yv, refined_v))

    keep_refined = refined_auc > base_auc
    model = refined if keep_refined else base_best
    use_iter = n_ref_trees if keep_refined else best_iter

    preds = []
    for Xo in others:
        raw = model.predict(Xo, raw_score=True, num_iteration=use_iter)
        preds.append(_raw_to_prob(raw))

    info = {
        "best_iteration": use_iter,
        "base_best_iteration": best_iter,
        "refinement_kept": bool(keep_refined),
        "refinement_rounds_attempted": 300,
        "xv_auc_base": base_auc,
        "xv_auc_refined": refined_auc,
    }
    return preds, info


if __name__ == "__main__":
    main()
