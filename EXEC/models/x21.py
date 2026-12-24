"""X-21: LightGBM on several resolutions of target encoding.

Exact values of a 0.1-step column have about 2000 rows each, so one exact encoding is noisy. For every column this adds
exact encodings with weak and strong shrinkage, and for numeric columns encodings smoothed over neighbouring values
(Gaussian weights over the rank position, two widths) plus the gap between exact and smoothed, which isolates spikes.
"""
import lightgbm as lgb

NAME = "x21_multi_te"
PIP = []
WIDTHS = (0.01, 0.05)


def _tables(x, y, numeric):
    """Return a function that maps values to a block of encodings learned from (x, y)."""
    v, inv = np.unique(x, return_inverse=True)
    n, s, pr = np.bincount(inv).astype(float), np.bincount(inv, weights=y), y.mean()
    lg = lambda p: np.log(p / (1 - p))
    base = lg(pr)
    cols = [lg((s + m * pr) / (n + m)) for m in (5.0, 100.0)]
    if numeric and len(v) > 8:
        pos = (np.cumsum(n) - n / 2) / n.sum()
        smooth = []
        for h in WIDTHS:
            K = np.exp(-0.5 * ((pos[:, None] - pos[None, :]) / h) ** 2) if len(v) <= 1500 else None
            if K is None:  # many levels: smooth on a fine grid of rank positions
                g = np.minimum((pos * 1000).astype(int), 999)
                gn, gs, c = np.bincount(g, n, 1000), np.bincount(g, s, 1000), (np.arange(1000) + 0.5) / 1000
                K = np.exp(-0.5 * ((c[:, None] - c[None, :]) / h) ** 2)
                q = ((K @ gs + 20 * pr) / (K @ gn + 20))[g]
            else:
                q = (K @ s + 20 * pr) / (K @ n + 20)
            smooth.append(lg(q))
        cols += smooth + [cols[1] - smooth[0]]
    T = np.stack(cols, 1).astype(np.float32)
    fill = np.array([base] * 2 + ([base] * len(WIDTHS) + [0.0] if T.shape[1] > 2 else []), np.float32)

    def apply(z):
        i = np.minimum(np.searchsorted(v, z), len(v) - 1)
        out = T[i].copy()
        new = v[i] != z
        out[new] = fill
        if numeric and T.shape[1] > 2 and new.any():  # unseen numbers take the smoothed value of the nearest level
            lo = np.maximum(i[new] - 1, 0)
            near = np.where(np.abs(v[lo] - z[new]) < np.abs(v[i[new]] - z[new]), lo, i[new])
            out[np.ix_(new, range(2, 2 + len(WIDTHS)))] = T[near][:, 2:2 + len(WIDTHS)]
        return out
    return apply


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    M, ns = [Xv] + others, set(num)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed + 4000).split(Xi, yi))
    tr, ot = [], [[] for _ in M]
    for j in range(Xi.shape[1]):
        full = _tables(Xi[:, j], yi, j in ns)
        for Z, o in zip(M, ot):
            o.append(full(Z[:, j]))
        block = np.empty((len(yi), ot[0][-1].shape[1]), np.float32)
        for a, b in folds:
            t = _tables(Xi[a, j], yi[a], j in ns)(Xi[b, j])
            assert t.shape[1] == block.shape[1], "a column changed its number of encodings between folds"
            block[b] = t
        tr.append(block)
    A = np.hstack([Xi.astype(np.float32)] + tr)
    B = [np.hstack([Z.astype(np.float32)] + o) for Z, o in zip(M, ot)]
    par = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=15, max_depth=4, bagging_fraction=0.8,
               bagging_freq=1, feature_fraction=0.35, lambda_l2=10.0, seed=seed, verbose=-1)
    d = lgb.Dataset(A, yi, categorical_feature=cat)
    m = lgb.train(par, d, 3000, valid_sets=[lgb.Dataset(B[0], yv, reference=d)], callbacks=[lgb.early_stopping(150, verbose=False)])
    return [m.predict(Z) for Z in B[1:]], dict(best_iteration=m.best_iteration, features=A.shape[1])
