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
