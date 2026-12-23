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
