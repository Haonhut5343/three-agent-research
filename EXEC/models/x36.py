"""X-36: averaged one-dependence estimators followed by a LightGBM correction.

Draft by D4 (round 118), reviewed by Claude, logic unchanged.
"""
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

NAME = "x36_aode_glmstart"
PIP = []
TRANSDUCTIVE = True

_X36_M_TE = 20.0
_X36_M_ODE = 20.0
_X36_ALPHA_ODE = 0.5
_X36_PAIRS = [(15, 17), (13, 17), (4, 15), (10, 16)]


def _x36_sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _x36_te_fit(x, y, m):
    v, inv = np.unique(x, return_inverse=True)
    n, s, pr = np.bincount(inv), np.bincount(inv, weights=y), y.mean()
    p = (s + m * pr) / (n + m)
    lo, base = np.log(p / (1.0 - p)), np.log(pr / (1.0 - pr))

    def f(z):
        i = np.minimum(np.searchsorted(v, z), len(v) - 1)
        return np.where(v[i] == z, lo[i], base)

    return f


def _x36_keys(X, num, ref):
    K = [X[:, j] for j in range(X.shape[1])]
    for j in num:
        t = np.round(X[:, j] * 10.0).astype(np.int64)
        if ref["decimal"][j]:
            K += [t // 10, t % 10]
    q = np.round(X[:, ref["income"]]).astype(np.int64)
    lead_pow = np.maximum(
        np.floor(np.log10(np.maximum(q, 1))).astype(np.int64) - 2, 0
    )
    K += [
        q // 100 % 10,
        q % 100,
        q // (10 ** lead_pow),
    ]
    for a, b in ref["pairs"]:
        K.append(
            ref["bin"](a, X[:, a]).astype(np.int64) * 1000
            + ref["bin"](b, X[:, b]).astype(np.int64)
        )
    return np.stack([k.astype(np.float64) for k in K], axis=1)


def _x36_make_T(A, Xi, yi, num, cat, seed, nlev):
    ref = dict(
        decimal={
            j: bool(np.any(np.abs(Xi[:, j] - np.round(Xi[:, j])) > 1e-6))
            for j in num
        },
        income=max(nlev, key=nlev.get),
        pairs=_X36_PAIRS,
        bin=lambda j, z: (
            np.searchsorted(
                ref_edges[j], z, side="right"
            )
            if nlev.get(j, 0) > 20
            else np.round(z).astype(np.int64) + 1
        ),
    )
    ref_edges = {
        j: np.unique(np.quantile(Xi[:, j], np.linspace(0.0, 1.0, 21)[1:-1]))
        for j in num
    }
    K = _x36_keys(A, num, ref)
    ni = len(Xi)
    T = np.empty(K.shape, dtype=np.float32)

    skf = StratifiedKFold(5, shuffle=True, random_state=seed + 4000)
    for a, b in skf.split(np.zeros(ni, dtype=np.int8), yi):
        for j in range(K.shape[1]):
            T[b, j] = _x36_te_fit(K[a, j], yi[a], _X36_M_TE)(K[b, j])
    for j in range(K.shape[1]):
        T[ni:, j] = _x36_te_fit(K[:ni, j], yi, _X36_M_TE)(K[ni:, j])
    return T


def _x36_map_exact(train_vals, all_vals):
    v = np.unique(train_vals)
    if len(v) == 0:
        return np.zeros(len(all_vals), dtype=np.int32), 1
    idx = np.searchsorted(v, all_vals)
    safe = np.minimum(idx, len(v) - 1)
    ok = (idx < len(v)) & (v[safe] == all_vals)
    code = np.where(ok, idx + 1, 0).astype(np.int32)
    return code, len(v) + 1


def _x36_ode_encodings(A, ni, num, nlev):
    ncol = A.shape[1]
    numset = set(num)
    income_idx = max(nlev, key=nlev.get)
    P, C, npar, nchild = [], [], [], []

    for p in range(ncol):
        if p in numset and nlev.get(p, 0) > 20:
            edges = np.unique(
                np.quantile(A[:ni, p], np.linspace(0.0, 1.0, 21)[1:-1])
            )
            code = np.searchsorted(edges, A[:, p], side="right").astype(np.int32)
            P.append(code)
            npar.append(len(edges) + 1)
        else:
            code, npv = _x36_map_exact(A[:ni, p], A[:, p])
            P.append(code)
            npar.append(npv)

    for j in range(ncol):
        if j == income_idx:
            vals = np.floor(A[:, j] / 100.0)
        else:
            vals = A[:, j]
        code, ncv = _x36_map_exact(vals[:ni], vals)
        C.append(code)
        nchild.append(ncv)

    return P, C, npar, nchild


def _x36_ode_fit_score(P, C, npar, nchild, fit_idx, score_idx, yi, S):
    ncol = len(P)
    fit_idx = np.asarray(fit_idx)
    score_idx = np.asarray(score_idx)
    yfit = (yi[fit_idx] > 0.5).astype(np.int8)
    n1 = int(yfit.sum())
    n0 = len(fit_idx) - n1

    Psub = [P[p][fit_idx] for p in range(ncol)]
    Csub = [C[j][fit_idx] for j in range(ncol)]
    Psc = [P[p][score_idx] for p in range(ncol)]
    Csc = [C[j][score_idx] for j in range(ncol)]

    par0, par1 = [None] * ncol, [None] * ncol
    ch0, ch1 = [None] * ncol, [None] * ncol

    for p in range(ncol):
        u = npar[p]
        bc = np.bincount(Psub[p] * 2 + yfit, minlength=2 * u)
        par0[p] = bc[0::2]
        par1[p] = bc[1::2]

    for j in range(ncol):
        v = nchild[j]
        bc = np.bincount(Csub[j] * 2 + yfit, minlength=2 * v)
        ch0[j] = bc[0::2]
        ch1[j] = bc[1::2]

    pm0 = [
        (ch0[j].astype(np.float64) + _X36_ALPHA_ODE)
        / (n0 + _X36_ALPHA_ODE * nchild[j])
        for j in range(ncol)
    ]
    pm1 = [
        (ch1[j].astype(np.float64) + _X36_ALPHA_ODE)
        / (n1 + _X36_ALPHA_ODE * nchild[j])
        for j in range(ncol)
    ]

    for p in range(ncol):
        u = npar[p]
        pp0 = (par0[p].astype(np.float64) + _X36_ALPHA_ODE) / (
            n0 + _X36_ALPHA_ODE * u
        )
        pp1 = (par1[p].astype(np.float64) + _X36_ALPHA_ODE) / (
            n1 + _X36_ALPHA_ODE * u
        )
        self_llr = np.log(pp1 / pp0)
        acc = self_llr[Psc[p]].astype(np.float32)

        denlog = np.log(
            (par0[p].astype(np.float64) + _X36_M_ODE)
            / (par1[p].astype(np.float64) + _X36_M_ODE)
        )

        for j in range(ncol):
            if j == p:
                continue
            v = nchild[j]
            sz = u * v
            idx = Psub[p] * v + Csub[j]
            bc = np.bincount(idx * 2 + yfit, minlength=2 * sz)
            c0 = bc[0::2].reshape(u, v)
            c1 = bc[1::2].reshape(u, v)

            num0 = c0 + _X36_M_ODE * pm0[j][None, :]
            num1 = c1 + _X36_M_ODE * pm1[j][None, :]
            llr = np.log(num1 / num0) + denlog[:, None]
            tab = llr.astype(np.float32).reshape(-1)
            acc += tab[Psc[p] * v + Csc[j]]

        S[p, score_idx] = acc


def _x36_ode_scores(A, yi, num, nlev, ni, seed):
    P, C, npar, nchild = _x36_ode_encodings(A, ni, num, nlev)
    ncol = A.shape[1]
    S = np.empty((ncol, len(A)), dtype=np.float32)

    skf = StratifiedKFold(5, shuffle=True, random_state=seed + 5000)
    for a, b in skf.split(np.zeros(ni, dtype=np.int8), yi):
        _x36_ode_fit_score(P, C, npar, nchild, a, b, yi, S)

    fit_all = np.arange(ni)
    score_other = np.arange(ni, len(A))
    if len(score_other) > 0:
        _x36_ode_fit_score(P, C, npar, nchild, fit_all, score_other, yi, S)
    return S


def _x36_start(F, yi, seed):
    mu = np.mean(F[0], axis=0, dtype=np.float64)
    sd = np.std(F[0], axis=0, dtype=np.float64) + 1e-6
    Z = [(f.astype(np.float64) - mu) / sd for f in F]

    def mk():
        return LogisticRegression(C=0.05, max_iter=500)

    b0 = np.empty(len(yi), dtype=np.float64)
    skf = StratifiedKFold(5, shuffle=True, random_state=seed + 3000)
    for a, b in skf.split(np.zeros(len(yi), dtype=np.int8), yi):
        b0[b] = mk().fit(Z[0][a], yi[a]).decision_function(Z[0][b])

    g = mk().fit(Z[0], yi)
    return [b0] + [g.decision_function(z) for z in Z[1:]]


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    seed = int(seed)
    others = list(others)
    parts = [Xi, Xv] + others
    lens = np.cumsum([0] + [len(z) for z in parts]).astype(np.int64)
    A = np.vstack(parts)
    ni = len(Xi)

    nlev = {j: len(np.unique(Xi[:, j])) for j in num}
    T = _x36_make_T(A, Xi, yi, num, cat, seed, nlev)
    S = _x36_ode_scores(A, yi, num, nlev, ni, seed)
    ST = S.T

    F = []
    for k in range(len(parts)):
        a, b = int(lens[k]), int(lens[k + 1])
        F.append(
            np.hstack([T[a:b], ST[a:b]]).astype(np.float32)
        )

    del T, S, ST, A
    starts = _x36_start(F, yi, seed)

    par = dict(
        objective="binary",
        metric="auc",
        learning_rate=0.03,
        num_leaves=6,
        max_depth=4,
        min_data_in_leaf=300,
        bagging_fraction=0.8,
        bagging_freq=1,
        feature_fraction=0.3,
        lambda_l2=20.0,
        max_bin=511,
        seed=seed,
        verbose=-1,
    )

    d = lgb.Dataset(F[0], yi, init_score=starts[0])
    v = lgb.Dataset(F[1], yv, reference=d, init_score=starts[1])
    m = lgb.train(
        par,
        d,
        5000,
        valid_sets=[v],
        callbacks=[lgb.early_stopping(200, verbose=False)],
    )

    out = [
        _x36_sigmoid(b + m.predict(f, raw_score=True))
        for f, b in zip(F[2:], starts[2:])
    ]
    raw_v = m.predict(F[1], raw_score=True)
    info = dict(
        best_iteration=int(m.best_iteration),
        start_auc_inner=round(float(auc(yv, starts[1])), 6),
        auc_inner=round(float(auc(yv, starts[1] + raw_v)), 6),
        n_features=int(F[0].shape[1]),
    )
    return out, info
