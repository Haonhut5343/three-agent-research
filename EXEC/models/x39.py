"""x39: X-23 with a cyclic boosted additive-logit start on exact key levels.

Draft by D5 (round 117), reviewed by Claude: tests and timing only, logic unchanged.
"""
import lightgbm as lgb

NAME = "x39_cyclic_gamstart"
PIP = []
TRANSDUCTIVE = True

M_TE = 20.0
PAIRS = [(15, 17), (13, 17), (4, 15), (10, 16)]
LAM = 20.0
GAM_LR = 0.05
GAM_MAX_ROUNDS = 300
GAM_PATIENCE = 20
KERNEL_CENTER = 0.5
KERNEL_SIDE = 0.25


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _bin_column(j, z, ref):
    if ref["nlev"][j] > 20:
        return np.searchsorted(ref["edges"][j], z, side="right")
    return np.round(z).astype(np.int64) + 1


def _iter_keys(A, num, cat, ref):
    nums = set(num)
    for j in range(A.shape[1]):
        yield A[:, j], (j in nums)

    for j in num:
        if ref["decimal"][j]:
            t = np.round(A[:, j] * 10.0).astype(np.int64)
            yield t // 10, True
            yield t % 10, False

    q = np.round(A[:, ref["income"]]).astype(np.int64)
    yield q // 100 % 10, False
    yield q % 100, False
    lg = np.floor(np.log10(np.maximum(q, 1))).astype(np.int64)
    yield q // (10 ** np.maximum(lg - 2, 0)), False

    for a, b in PAIRS:
        ka = _bin_column(a, A[:, a], ref)
        kb = _bin_column(b, A[:, b], ref)
        yield ka * 1000 + kb, False


def features(Xi, yi, Xv, others, num, cat, seed):
    """Raw nested target encodings for LightGBM plus compact exact-level key codes."""
    segs = [Xi, Xv] + list(others)
    lens = np.cumsum([0] + [len(z) for z in segs])
    A = np.vstack(segs)

    nlev = {j: len(np.unique(Xi[:, j])) for j in num}
    income = max(nlev, key=nlev.get)
    decimal = {
        j: bool(np.any(np.abs(Xi[:, j] - np.round(Xi[:, j])) > 1e-6))
        for j in num
    }
    edges = {}
    qs = np.linspace(0.0, 1.0, 21)[1:-1]
    for j in num:
        if nlev[j] > 20:
            edges[j] = np.unique(np.quantile(Xi[:, j], qs))
        else:
            edges[j] = np.empty(0, dtype=np.float64)

    ref = dict(nlev=nlev, income=income, decimal=decimal, edges=edges)
    m = A.shape[1] + 2 * sum(decimal.values()) + 3 + len(PAIRS)

    codes = np.empty((m, len(A)), dtype=np.int32)
    n_levels = []
    ordered = []

    for j, (key, is_ordered) in enumerate(_iter_keys(A, num, cat, ref)):
        vals, inv = np.unique(key, return_inverse=True)
        codes[j] = inv.astype(np.int32, copy=False)
        n_levels.append(len(vals))
        ordered.append(bool(is_ordered))

    del A
    nA = codes.shape[1]
    ni = len(Xi)
    T = np.empty((m, nA), dtype=np.float32)

    for a, b in StratifiedKFold(
        5, shuffle=True, random_state=seed + 4000
    ).split(Xi, yi):
        ya = yi[a]
        pr = float(ya.mean())
        for j in range(m):
            L = n_levels[j]
            c = codes[j, :ni]
            nn = np.bincount(c[a], minlength=L)
            ss = np.bincount(c[a], weights=ya, minlength=L)
            p = (ss + M_TE * pr) / (nn + M_TE)
            lo = np.log(p / (1.0 - p))
            T[j, b] = lo[c[b]]

    pr = float(yi.mean())
    for j in range(m):
        L = n_levels[j]
        c = codes[j, :ni]
        nn = np.bincount(c, minlength=L)
        ss = np.bincount(c, weights=yi, minlength=L)
        p = (ss + M_TE * pr) / (nn + M_TE)
        lo = np.log(p / (1.0 - p))
        T[j, ni:] = lo[codes[j, ni:]]

    T_cuts = [T[:, lens[i]:lens[i + 1]].T for i in range(len(segs))]
    K_cuts = [codes[:, lens[i]:lens[i + 1]] for i in range(len(segs))]
    return T_cuts, K_cuts, n_levels, ordered


def _derivatives(F, y, e, p, g, w):
    np.negative(F, out=e)
    np.exp(e, out=e)
    e += 1.0
    np.reciprocal(e, out=p)
    np.subtract(p, y, out=g)
    np.subtract(1.0, p, out=w)
    w *= p


def _gam_core(tr_codes, y, n_levels, ordered, n_rounds,
              val_codes=None, yval=None):
    y = np.asarray(y, dtype=np.float64)
    m, n = tr_codes.shape
    active = [j for j in range(m) if n_levels[j] > 1]
    fs = [np.zeros(n_levels[j], dtype=np.float64) if n_levels[j] > 1 else None
          for j in range(m)]

    prior = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    b = float(np.log(prior / (1.0 - prior)))
    Ftr = np.full(n, b, dtype=np.float64)

    Fv = None
    if val_codes is not None:
        Fv = np.full(val_codes.shape[1], b, dtype=np.float64)

    e = np.empty(n, dtype=np.float64)
    p = np.empty(n, dtype=np.float64)
    g = np.empty(n, dtype=np.float64)
    w = np.empty(n, dtype=np.float64)

    best_auc = -np.inf
    best_round = 0
    bad = 0

    for r in range(1, n_rounds + 1):
        _derivatives(Ftr, y, e, p, g, w)
        den = float(w.sum()) + 1e-12
        delta = -GAM_LR * float(g.sum()) / den
        b += delta
        Ftr += delta
        if Fv is not None:
            Fv += delta

        for j in active:
            _derivatives(Ftr, y, e, p, g, w)
            c = tr_codes[j]
            L = n_levels[j]
            sg = np.bincount(c, weights=g, minlength=L)
            sw = np.bincount(c, weights=w, minlength=L)
            f = fs[j]

            delta = -GAM_LR * (sg + LAM * f) / (sw + LAM)

            if ordered[j] and L > 1:
                sm = KERNEL_CENTER * delta
                sm[1:] += KERNEL_SIDE * delta[:-1]
                sm[:-1] += KERNEL_SIDE * delta[1:]
                sm[0] += KERNEL_SIDE * delta[0]
                sm[-1] += KERNEL_SIDE * delta[-1]
                delta = sm

            f += delta
            Ftr += delta[c]
            if Fv is not None:
                Fv += delta[val_codes[j]]

        if Fv is not None:
            score = auc(yval, Fv)
            if score > best_auc:
                best_auc = score
                best_round = r
                bad = 0
            else:
                bad += 1
                if bad >= GAM_PATIENCE:
                    break

    return b, fs, active, best_round, best_auc


def _gam_predict(b, fs, active, pred_codes):
    out = []
    for pc in pred_codes:
        z = np.full(pc.shape[1], b, dtype=np.float64)
        for j in active:
            z += fs[j][pc[j]]
        out.append(z)
    return out


def _gam_fit_predict(tr_codes, y, pred_codes, n_levels, ordered, n_rounds):
    b, fs, active, _, _ = _gam_core(
        tr_codes, y, n_levels, ordered, n_rounds
    )
    return _gam_predict(b, fs, active, pred_codes)


def _choose_rounds(tr_codes, y, val_codes, yval, n_levels, ordered):
    _, _, _, best_round, _ = _gam_core(
        tr_codes, y, n_levels, ordered, GAM_MAX_ROUNDS,
        val_codes=val_codes, yval=yval
    )
    return best_round


def _start(K_cuts, yi, n_levels, ordered, n_rounds, seed):
    X0 = K_cuts[0]
    b0 = np.empty(len(yi), dtype=np.float64)

    for a, b in StratifiedKFold(
        5, shuffle=True, random_state=seed + 3000
    ).split(X0.T, yi):
        pred = _gam_fit_predict(
            X0[:, a], yi[a], [X0[:, b]], n_levels, ordered, n_rounds
        )
        b0[b] = pred[0]

    rest = _gam_fit_predict(
        X0, yi, K_cuts[1:], n_levels, ordered, n_rounds
    )
    return [b0] + rest


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    T_cuts, K_cuts, n_levels, ordered = features(
        Xi, yi, Xv, others, num, cat, seed
    )

    n_rounds = _choose_rounds(
        K_cuts[0], yi, K_cuts[1], yv, n_levels, ordered
    )
    s = _start(K_cuts, yi, n_levels, ordered, n_rounds, seed)

    segs = [Xi, Xv] + list(others)
    Z = [
        np.hstack([X, t]).astype(np.float32)
        for X, t in zip(segs, T_cuts)
    ]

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

    d = lgb.Dataset(Z[0], yi, categorical_feature=cat, init_score=s[0])
    m = lgb.train(
        par,
        d,
        5000,
        valid_sets=[lgb.Dataset(Z[1], yv, reference=d, init_score=s[1])],
        callbacks=[lgb.early_stopping(200, verbose=False)],
    )

    out = [
        sigmoid(b + m.predict(z, raw_score=True))
        for z, b in zip(Z[2:], s[2:])
    ]

    info = dict(
        best_iteration=m.best_iteration,
        start_rounds=int(n_rounds),
        start_auc_inner=round(float(auc(yv, s[1])), 6),
        auc_inner=round(
            float(auc(yv, s[1] + m.predict(Z[1], raw_score=True))), 6
        ),
    )
    return out, info
