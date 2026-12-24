"""X-52: CatBoost depth 4 from the additive start, with generative field evidence.

Built on X-26. The raw columns and encodings are unchanged. Per-column evidence
from the generative transformer is split off exactly as in X-50 and added both
to the additive start and to the CatBoost features. Works with no evidence.
Draft by D4 (round 122), reviewed by Claude, unchanged.
"""
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression

NAME = "x52_cat_evidence"
FIELDS_FROM = ["x46_gentf_random"]
PIP = []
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


def _pool(Z, cat, y=None, b=None):
    d = pd.DataFrame(Z)
    for j in cat:
        d[j] = d[j].astype(int).astype(str)
    return Pool(d, y, cat_features=list(cat), baseline=b)


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    # Split off evidence beyond the raw columns, exactly as in X-50.
    d = max(num + cat) + 1
    E = [X[:, d:] for X in [Xi, Xv] + others]
    E = [np.hstack([e, e.sum(1, keepdims=True)]) if e.shape[1] else e for e in E]
    n_evidence = E[0].shape[1]
    Xi, Xv, others = Xi[:, :d], Xv[:, :d], [X[:, :d] for X in others]

    # X-26 encodings, with evidence appended so it enters both the additive start and the model features.
    T, _, names = features(Xi, yi, Xv, others, num, cat, seed)
    T = [np.hstack([t, e]).astype(np.float32) for t, e in zip(T, E)]
    s = _start(T, yi, seed)
    Z = [np.hstack([X, t]) for X, t in zip([Xi, Xv] + others, T)]

    dtr, dva = _pool(Z[0], cat, yi, s[0]), _pool(Z[1], cat, yv, s[1])
    for dev in ("GPU", "CPU"):
        try:
            m = CatBoostClassifier(iterations=4000, depth=4, learning_rate=0.04, l2_leaf_reg=10, bootstrap_type="Bernoulli", subsample=0.8,
                                   max_ctr_complexity=1, eval_metric="AUC", random_seed=seed, task_type=dev, verbose=False, allow_writing_files=False)
            m.fit(dtr, eval_set=dva, early_stopping_rounds=200, use_best_model=True)
            break
        except Exception as e:
            if dev == "CPU":
                raise
            print("CatBoost GPU not used:", str(e)[:120], flush=True)

    out = [sigmoid(m.predict(_pool(z, cat, None, b), prediction_type="RawFormulaVal")) for z, b in zip(Z[2:], s[2:])]
    return out, dict(best_iteration=m.get_best_iteration(), device=dev, evidence_columns=n_evidence)
