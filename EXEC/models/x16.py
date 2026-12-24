"""X-16: lgb_res with stronger ridge penalties. X-01 picked the lower edge of its C grid in every fold."""
import lightgbm as lgb
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

NAME = "x16_res_lowc"
PIP = []
CS = (0.001, 0.003, 0.01, 0.03)
LGB = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=15, max_depth=4,
           bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8, lambda_l2=5.0,
           seed=1001, verbose=-1)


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


def fit_lgb(Xi, yi, Xv, yv, cat, seed, init=(None, None), rounds=2500):
    dtr = lgb.Dataset(Xi, yi, categorical_feature=cat, init_score=init[0], free_raw_data=True)
    dva = lgb.Dataset(Xv, yv, reference=dtr, init_score=init[1])
    return lgb.train(dict(LGB, seed=seed), dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    gs = {C: fit_glm(Xi, yi, num, C) for C in CS}
    scores = {C: auc(yv, h(Xv)) for C, h in gs.items()}
    C = max(scores, key=scores.get)
    g = gs[C]
    m = fit_lgb(Xi, yi, Xv, yv, cat, seed, init=(crossfit_glm(Xi, yi, num, C, seed + 3000), g(Xv)))
    return [sigmoid(g(Z) + m.predict(Z, raw_score=True)) for Z in others], dict(best_iteration=m.best_iteration, C=C, inner=" ".join(f"{k}:{u:.6f}" for k, u in scores.items()))
