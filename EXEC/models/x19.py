"""X-19: LightGBM student with fold-strict soft labels on the test rows.

The student sees the training rows with true labels and the test rows with soft labels at weight W. Target encodings use true labels
only. The teacher for outer fold f never saw fold f, so OOF scores stay honest.
"""
import lightgbm as lgb

NAME = "x19_lgb_student"
PIP = []
W = 0.4
TEACHER = ["lgb_te_b5", "lgb_res_b5", "xgb_hist_te_b5", "cb_x10_te_b5", "X12_LinTE_b5", "x18_cat_from_glm_b5"]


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


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed, soft):
    Xs, ps = soft
    ti, (tv, ts, *to) = te_all(Xi, yi, [Xv, Xs] + others, seed + 4000)
    lab, w = np.r_[yi.astype(float), ps], np.r_[np.ones(len(yi)), np.full(len(ps), W)]
    Z = np.vstack([np.hstack([Xi, ti]), np.hstack([Xs, ts])])
    par = dict(objective="cross_entropy", metric="auc", learning_rate=0.03, num_leaves=15, max_depth=4, bagging_fraction=0.8,
               bagging_freq=1, feature_fraction=0.6, lambda_l2=5.0, seed=seed, verbose=-1)
    d = lgb.Dataset(Z, lab, weight=w, categorical_feature=cat)
    m = lgb.train(par, d, 4000, valid_sets=[lgb.Dataset(np.hstack([Xv, tv]), yv, reference=d)], callbacks=[lgb.early_stopping(150, verbose=False)])
    return [m.predict(np.hstack([Q, t])) for Q, t in zip(others, to)], dict(best_iteration=m.best_iteration)
