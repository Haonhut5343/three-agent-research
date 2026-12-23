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
