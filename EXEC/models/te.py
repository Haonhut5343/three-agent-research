"""X-01 arm lgb_te as a harness model."""
import lightgbm as lgb

NAME = "lgb_te"
PIP = []
LGB = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=15, max_depth=4,
           bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8, lambda_l2=5.0,
           seed=1001, verbose=-1)


def te_fit(x, y, prior, m=20.0):
    v, inv = np.unique(x, return_inverse=True)
    n, s = np.bincount(inv), np.bincount(inv, weights=y)
    p = (s + m * prior) / (n + m)
    lo, base = np.log(p / (1 - p)), np.log(prior / (1 - prior))

    def apply(z):
        i = np.minimum(np.searchsorted(v, z), len(v) - 1)
        return np.where(v[i] == z, lo[i], base)
    return apply


def te_all(X, y, others, seed):
    """Fitted rows get cross-fitted encodings. All other rows use the full fitted table."""
    tr = np.empty(X.shape, np.float32)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        for j in range(X.shape[1]):
            tr[b, j] = te_fit(X[a, j], y[a], y[a].mean())(X[b, j])
    outs = [np.empty(Z.shape, np.float32) for Z in others]
    for j in range(X.shape[1]):
        f = te_fit(X[:, j], y, y.mean())
        for Z, o in zip(others, outs):
            o[:, j] = f(Z[:, j])
    return tr, outs


def fit_lgb(Xi, yi, Xv, yv, cat, seed, init=(None, None), rounds=2500):
    dtr = lgb.Dataset(Xi, yi, categorical_feature=cat, init_score=init[0], free_raw_data=True)
    dva = lgb.Dataset(Xv, yv, reference=dtr, init_score=init[1])
    return lgb.train(dict(LGB, seed=seed), dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    ti, (tv, *to) = te_all(Xi, yi, [Xv] + others, seed + 4000)
    m = fit_lgb(np.hstack([Xi, ti]), yi, np.hstack([Xv, tv]), yv, cat, seed)
    return [m.predict(np.hstack([Z, t])) for Z, t in zip(others, to)], dict(best_iteration=m.best_iteration)
