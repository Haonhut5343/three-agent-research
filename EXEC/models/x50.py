"""X-50: X-23 on top of the generative model. The start and the trees also see the log-likelihood ratio of every column from X-46.

Those ratios are outer OOF values, so every training row was scored by a network that never saw it. Test rows get the mean of the
fold networks. The strongest public single models use this kind of input ("field LLR"). Without the X-46 file it equals X-23.
"""
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

NAME = "x50_field_evidence"
FIELDS_FROM = ["x46_gentf_random"]
PIP = []
TRANSDUCTIVE = True  # value counts use all rows, never labels
M_TE = 20.0
PAIRS = [(15, 17), (13, 17), (4, 15), (10, 16)]  # engagement x performance, manager x performance, hike x engagement, overtime x balance


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _te_fit(x, y, m):
    v, inv = np.unique(x, return_inverse=True)
    n, s, pr = np.bincount(inv), np.bincount(inv, weights=y), y.mean()
    p = (s + m * pr) / (n + m)
    lo, base = np.log(p / (1 - p)), np.log(pr / (1 - pr))

    def f(z):
        i = np.minimum(np.searchsorted(v, z), len(v) - 1)
        return np.where(v[i] == z, lo[i], base)
    return f


def _keys(X, num, cat, ref):
    """Label-free discrete keys: exact values, integer part, tenths digit, income digits, a few pairs. ref fixes which columns are decimal."""
    K = [X[:, j] for j in range(X.shape[1])]
    names = [f"v{j}" for j in range(X.shape[1])]
    for j in num:
        t = np.round(X[:, j] * 10).astype(np.int64)
        if ref["decimal"][j]:
            K += [t // 10, t % 10]
            names += [f"int{j}", f"dig{j}"]
    q = np.round(X[:, ref["income"]]).astype(np.int64)
    K += [q // 100 % 10, q % 100, q // 10 ** np.maximum(np.floor(np.log10(np.maximum(q, 1))).astype(np.int64) - 2, 0)]
    names += ["inc_hundreds", "inc_last2", "inc_lead3"]
    for a, b in ref["pairs"]:
        K.append(ref["bin"](a, X[:, a]) * 1000 + ref["bin"](b, X[:, b]))
        names.append(f"p{a}x{b}")
    return np.stack([k.astype(np.float64) for k in K], 1), names


def features(Xi, yi, Xv, others, num, cat, seed):
    """Raw columns, nested target encodings of all keys, and value counts over all rows (counts use no labels)."""
    M = [Xi, Xv] + others
    lens = np.cumsum([0] + [len(Z) for Z in M])
    A = np.vstack(M)
    nlev = {j: len(np.unique(Xi[:, j])) for j in num}
    e = {j: np.unique(np.quantile(Xi[:, j], np.linspace(0, 1, 21)[1:-1])) for j in num}
    ref = dict(decimal={j: bool(np.any(np.abs(Xi[:, j] - np.round(Xi[:, j])) > 1e-6)) for j in num}, income=max(nlev, key=nlev.get), pairs=PAIRS,
               bin=lambda j, z: np.searchsorted(e[j], z, side="right") if nlev.get(j, 0) > 20 else np.round(z).astype(np.int64) + 1)
    K, names = _keys(A, num, cat, ref)
    cnt = []
    for j in num:
        _, inv, c = np.unique(A[:, j], return_inverse=True, return_counts=True)
        cnt.append(np.log(c[inv]))
    whole = np.stack([A[:, j] == np.round(A[:, j]) for j in num if ref["decimal"][j]], 1).sum(1) if any(ref["decimal"].values()) else np.zeros(len(A))
    ni = len(Xi)
    T = np.empty(K.shape, np.float32)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed + 4000).split(Xi, yi):
        for j in range(K.shape[1]):
            T[b, j] = _te_fit(K[a, j], yi[a], M_TE)(K[b, j])
    for j in range(K.shape[1]):
        T[ni:, j] = _te_fit(K[:ni, j], yi, M_TE)(K[ni:, j])
    C = np.column_stack(cnt + [whole]).astype(np.float32)
    cut = lambda Z: [Z[lens[i]:lens[i + 1]] for i in range(len(M))]
    return cut(T), cut(C), names


def _start(T, yi, seed):
    """Additive logit: ridge logistic on the encodings. Cross-fitted for the fitted rows, full fit for the rest."""
    mu, sd = T[0].mean(0), T[0].std(0) + 1e-6
    Z = [((t - mu) / sd).astype(np.float64) for t in T]
    mk = lambda: LogisticRegression(C=0.05, max_iter=500)
    b0 = np.empty(len(yi))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed + 3000).split(Z[0], yi):
        b0[b] = mk().fit(Z[0][a], yi[a]).decision_function(Z[0][b])
    g = mk().fit(Z[0], yi)
    return [b0] + [g.decision_function(z) for z in Z[1:]]


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    d = max(num + cat) + 1  # raw columns first, evidence behind them
    E = [X[:, d:] for X in [Xi, Xv] + others]
    E = [np.hstack([e, e.sum(1, keepdims=True)]) if e.shape[1] else e for e in E]
    Xi, Xv, others = Xi[:, :d], Xv[:, :d], [X[:, :d] for X in others]
    T, C, names = features(Xi, yi, Xv, others, num, cat, seed)
    T = [np.hstack([t, e]).astype(np.float32) for t, e in zip(T, E)]
    s = _start(T, yi, seed)
    Z = [np.hstack([X, t]).astype(np.float32) for X, t, c in zip([Xi, Xv] + others, T, C)]
    par = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=6, max_depth=4, min_data_in_leaf=300, bagging_fraction=0.8,
               bagging_freq=1, feature_fraction=0.3, lambda_l2=20.0, max_bin=511, seed=seed, verbose=-1)
    d = lgb.Dataset(Z[0], yi, categorical_feature=cat, init_score=s[0])
    m = lgb.train(par, d, 5000, valid_sets=[lgb.Dataset(Z[1], yv, reference=d, init_score=s[1])], callbacks=[lgb.early_stopping(200, verbose=False)])
    out = [sigmoid(b + m.predict(z, raw_score=True)) for z, b in zip(Z[2:], s[2:])]
    return out, dict(evidence_columns=E[0].shape[1], best_iteration=m.best_iteration, start_auc_inner=round(auc(yv, s[1]), 6), auc_inner=round(auc(yv, s[1] + m.predict(Z[1], raw_score=True)), 6))
