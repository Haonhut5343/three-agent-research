"""X-33: X-23 with hierarchical target encodings. Everything else is unchanged.

Numeric columns: 20 quantile bins -> integer part (income: three leading digits) -> exact value, each level shrunk toward the level above.
Four extra pairs: each cell is shrunk toward the additive prediction of its two columns. Shrinkage strength by empirical Bayes.
Draft by D3 (round 114), largely rewritten by Claude: the draft picked wrong columns and lost the digit and category encodings.
"""
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

NAME = "x33_hierarchical"
PIP = []
TRANSDUCTIVE = True  # keys are built for all rows together, never with labels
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


def _eb_m(n, s, p):
    """Method-of-moments empirical-Bayes prior strength for beta-binomial groups."""
    mask = (n >= 2.0) & (p > 1e-5) & (p < 1.0 - 1e-5)
    if int(mask.sum()) < 2:
        return 20.0
    n2, s2, p2 = n[mask], s[mask], p[mask]
    w = p2 * (1.0 - p2)
    raw = s2 / n2
    Q = float(np.sum(n2 * (raw - p2) ** 2))
    W = float(np.sum(w))
    Nw = float(np.sum(n2 * w))
    den = Q - W
    num = Nw - Q
    if den <= max(1e-9, 1e-4 * W):
        return 500.0
    if num <= 0.0:
        return 0.5
    m = num / den
    if not np.isfinite(m):
        return 20.0
    return float(np.clip(m, 0.5, 500.0))


HPAIRS = [(23, 24), (24, 1), (10, 14), (15, 13)]  # department x role, role x level, overtime x burnout, engagement x manager


def _logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def _level(kf, y, prior_f, kt, prior_t):
    """One level: shrink each group toward the mean prior of its fitting rows. Unseen groups keep the prior."""
    u, inv = np.unique(kf, return_inverse=True)
    n, s = np.bincount(inv).astype(np.float64), np.bincount(inv, weights=y)
    par = np.bincount(inv, weights=prior_f) / n
    m = _eb_m(n, s, par)
    p = (s + m * par) / (n + m)
    i = np.minimum(np.searchsorted(u, kt), len(u) - 1)
    return p[inv], np.where(u[i] == kt, p[i], prior_t)


def _chains(X, num, ref):
    """Label-free keys of every numeric chain, coarse to fine."""
    out = []
    for j in num:
        c = [ref["bin"](j, X[:, j])] if ref["many"][j] else []
        if ref["decimal"][j]:
            c.append(np.floor(X[:, j] + 1e-6))
        if j == ref["income"]:
            q = np.maximum(np.round(X[:, j]), 1).astype(np.int64)
            scale = 10 ** np.maximum(np.floor(np.log10(q)).astype(np.int64) - 2, 0)
            c.append(q // scale * scale)
        out.append([k.astype(np.float64) for k in c] + [X[:, j]])
    return out


def _hier(chains, pairs, a, y, b):
    """Encodings of rows b, fitted on rows a with labels y."""
    base, out = y.mean(), []
    for c in chains:
        f, t = np.full(len(a), base), np.full(len(b), base)
        for k in c:
            f, t = _level(k[a], y, f, k[b], t)
            out.append(_logit(t))
    for u, v in pairs:
        one = [_level(k[a], y, np.full(len(a), base), k[b], np.full(len(b), base)) for k in (u, v)]
        f, t = (sigmoid(_logit(one[0][q]) + _logit(one[1][q]) - _logit(base)) for q in (0, 1))
        cell = np.round(u * 10) * 100000 + np.round(v * 10)
        out.append(_logit(_level(cell[a], y, f, cell[b], t)[1]))
    return np.stack(out, 1)


def _keys(X, num, cat, ref):
    """Label-free discrete keys: exact values, integer part, tenths digit, income digits, a few pairs. ref fixes which columns are decimal."""
    K = [X[:, j] for j in range(X.shape[1]) if j not in num]  # numeric columns are encoded by their chains
    names = [f"v{j}" for j in range(X.shape[1]) if j not in num]
    for j in num:
        t = np.round(X[:, j] * 10).astype(np.int64)
        if ref["decimal"][j]:
            K.append(t % 10)
            names.append(f"dig{j}")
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
    ref = dict(decimal={j: bool(np.any(np.abs(Xi[:, j] - np.round(Xi[:, j])) > 1e-6)) for j in num}, income=max(nlev, key=nlev.get), pairs=PAIRS, many={j: nlev[j] > 20 for j in num},
               bin=lambda j, z: np.searchsorted(e[j], z, side="right") if nlev.get(j, 0) > 20 else np.round(z).astype(np.int64) + 1)
    K, names = _keys(A, num, cat, ref)
    cnt = []
    for j in num:
        _, inv, c = np.unique(A[:, j], return_inverse=True, return_counts=True)
        cnt.append(np.log(c[inv]))
    whole = np.stack([A[:, j] == np.round(A[:, j]) for j in num if ref["decimal"][j]], 1).sum(1) if any(ref["decimal"].values()) else np.zeros(len(A))
    ni = len(Xi)
    T = np.empty(K.shape, np.float32)
    ch, hp = _chains(A, num, ref), [(A[:, u], A[:, v]) for u, v in HPAIRS]
    H = np.empty((len(A), sum(map(len, ch)) + len(hp)), np.float32)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed + 4000).split(Xi, yi):
        H[b] = _hier(ch, hp, a, yi[a], b)
        for j in range(K.shape[1]):
            T[b, j] = _te_fit(K[a, j], yi[a], M_TE)(K[b, j])
    for j in range(K.shape[1]):
        T[ni:, j] = _te_fit(K[:ni, j], yi, M_TE)(K[ni:, j])
    H[ni:] = _hier(ch, hp, np.arange(ni), yi, np.arange(ni, len(A)))
    T = np.hstack([T, H])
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
    T, C, names = features(Xi, yi, Xv, others, num, cat, seed)
    s = _start(T, yi, seed)
    Z = [np.hstack([X, t]).astype(np.float32) for X, t, c in zip([Xi, Xv] + others, T, C)]
    par = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=6, max_depth=4, min_data_in_leaf=300, bagging_fraction=0.8,
               bagging_freq=1, feature_fraction=0.3, lambda_l2=20.0, max_bin=511, seed=seed, verbose=-1)
    d = lgb.Dataset(Z[0], yi, categorical_feature=cat, init_score=s[0])
    m = lgb.train(par, d, 5000, valid_sets=[lgb.Dataset(Z[1], yv, reference=d, init_score=s[1])], callbacks=[lgb.early_stopping(200, verbose=False)])
    out = [sigmoid(b + m.predict(z, raw_score=True)) for z, b in zip(Z[2:], s[2:])]
    return out, dict(best_iteration=m.best_iteration, start_auc_inner=round(auc(yv, s[1]), 6), auc_inner=round(auc(yv, s[1] + m.predict(Z[1], raw_score=True)), 6))
