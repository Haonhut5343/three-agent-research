"""X-20: CatBoost student with fold-strict soft labels on the test rows.

The student sees the training rows with true labels and the test rows with soft labels at weight W. Target encodings use true labels
only. The teacher for outer fold f never saw fold f, so OOF scores stay honest.
"""
from catboost import CatBoostClassifier, Pool

NAME = "x20_cat_student"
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


def _pool(Z, cat, y=None, w=None):
    d = pd.DataFrame(Z)
    for j in cat:
        d[j] = d[j].astype(int).astype(str)
    return Pool(d, y, cat_features=list(cat), weight=w)


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed, soft):
    Xs, ps = soft
    ti, (tv, ts, *to) = te_all(Xi, yi, [Xv, Xs] + others, seed + 4000)
    lab, w = np.r_[yi.astype(float), ps], np.r_[np.ones(len(yi)), np.full(len(ps), W)]
    Z = np.vstack([np.hstack([Xi, ti]), np.hstack([Xs, ts])])
    dtr, dva = _pool(Z, cat, lab, w), _pool(np.hstack([Xv, tv]), cat, yv.astype(float))
    for dev in ("GPU", "CPU"):
        try:
            # CrossEntropy accepts labels in [0, 1]. Categorical statistics need a class border for soft labels.
            m = CatBoostClassifier(iterations=3000, depth=5, learning_rate=0.05, l2_leaf_reg=5, loss_function="CrossEntropy", eval_metric="CrossEntropy",
                                   bootstrap_type="Bernoulli", subsample=0.8, max_ctr_complexity=1, random_seed=seed, task_type=dev,
                                   verbose=False, allow_writing_files=False)
            m.fit(dtr, eval_set=dva, early_stopping_rounds=150, use_best_model=True)
            break
        except Exception as e:
            if dev == "CPU":
                raise
            print("CatBoost GPU not used:", str(e)[:120], flush=True)
    return [m.predict_proba(_pool(np.hstack([Q, t]), cat))[:, 1] for Q, t in zip(others, to)], dict(best_iteration=m.get_best_iteration(), device=dev)
