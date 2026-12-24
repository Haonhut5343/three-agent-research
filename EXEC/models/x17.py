"""X-17: LightGBM on raw columns and nested target encodings, started from the cross-fitted additive logit."""
import lightgbm as lgb
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

NAME = "x17_te_from_glm"
PIP = []
CFIX = 0.03


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class Design:
    """Sparse additive design. Levels, bins and scales are learned from the fitted rows only."""

    def __init__(self, num, min_count=20, bins=16):
        self.num, self.min_count, self.bins = num, min_count, bins

    def fit(self, X):
        self.levels, self.edges, self.scale = [], {}, {}
        for j in range(X.shape[1]):
            v, c = np.unique(X[:, j], return_counts=True)
            self.levels.append(v[c >= self.min_count])
            if j in self.num:
                self.edges[j] = np.unique(np.quantile(X[:, j], np.linspace(0, 1, self.bins + 1)[1:-1]))
                self.scale[j] = (X[:, j].mean(), X[:, j].std() + 1e-9)
        return self

    def transform(self, X):
        n, cols, vals, off = len(X), [], [], 0
        for j, lv in enumerate(self.levels):
            if len(lv):
                p = np.minimum(np.searchsorted(lv, X[:, j]), len(lv) - 1)
                cols.append(p + off); vals.append((lv[p] == X[:, j]).astype(np.float32))
                off += len(lv)
            if j in self.num:
                cols.append(np.searchsorted(self.edges[j], X[:, j], side="right") + off)
                vals.append(np.ones(n, np.float32)); off += len(self.edges[j]) + 1
                mu, sd = self.scale[j]
                cols.append(np.full(n, off)); vals.append(((X[:, j] - mu) / sd).astype(np.float32)); off += 1
        k = len(cols)
        m = sp.csr_matrix((np.stack(vals, 1).ravel(), np.stack(cols, 1).astype(np.int32).ravel(),
                           np.arange(0, n * k + 1, k)), shape=(n, off))
        m.eliminate_zeros()
        return m


def fit_glm(X, y, num, C):
    d = Design(num).fit(X)
    m = LogisticRegression(C=C, max_iter=200, tol=1e-4).fit(d.transform(X), y)
    return lambda Z: m.decision_function(d.transform(Z)).astype(np.float64)


def crossfit_glm(X, y, num, C, seed):
    out = np.empty(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        out[b] = fit_glm(X[a], y[a], num, C)(X[b])
    return out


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


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    g = fit_glm(Xi, yi, num, CFIX)
    base_i, base_v = crossfit_glm(Xi, yi, num, CFIX, seed + 3000), g(Xv)
    ti, (tv, *to) = te_all(Xi, yi, [Xv] + others, seed + 4000)
    par = dict(objective="binary", metric="auc", learning_rate=0.02, num_leaves=15, max_depth=4, bagging_fraction=0.8,
               bagging_freq=1, feature_fraction=0.5, lambda_l2=10.0, seed=seed, verbose=-1)
    dtr = lgb.Dataset(np.hstack([Xi, ti]), yi, categorical_feature=cat, init_score=base_i)
    dva = lgb.Dataset(np.hstack([Xv, tv]), yv, reference=dtr, init_score=base_v)
    m = lgb.train(par, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False)])
    return [sigmoid(g(Z) + m.predict(np.hstack([Z, t]), raw_score=True)) for Z, t in zip(others, to)], dict(best_iteration=m.best_iteration)
