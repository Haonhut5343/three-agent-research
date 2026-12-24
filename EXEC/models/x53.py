"""X-53: second-degree logistic model on per-column generative evidence.

Draft by D4 (round 123), reviewed by Claude, unchanged.
"""

import numpy as np

NAME = "x53_evidence_poly2"
FIELDS_FROM = ["x46_gentf_random"]
PIP = []
TRANSDUCTIVE = True

M_TE = 20.0
PAIRS_RAW = [(15, 17), (13, 17), (4, 15), (10, 16)]
BLOCK = 16384


def _sigmoid(z):
    z = np.clip(z, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32, copy=False)


def _te_fit(x, y, m):
    v, inv = np.unique(x, return_inverse=True)
    n = np.bincount(inv)
    s = np.bincount(inv, weights=y)
    pr = float(np.mean(y))
    p = (s + m * pr) / (n + m)
    lo = np.log(p / (1.0 - p))
    base = np.log(pr / (1.0 - pr))

    def f(z):
        i = np.minimum(np.searchsorted(v, z), len(v) - 1)
        return np.where(v[i] == z, lo[i], base)

    return f


def _keys(X, num, cat, ref):
    K = [X[:, j] for j in range(X.shape[1])]
    for j in num:
        t = np.round(X[:, j] * 10.0).astype(np.int64)
        if ref["decimal"][j]:
            K.append(t // 10)
            K.append(t % 10)
    q = np.round(X[:, ref["income"]]).astype(np.int64)
    K.append(q // 100 % 10)
    K.append(q % 100)
    lead = np.maximum(
        np.floor(np.log10(np.maximum(q, 1))).astype(np.int64) - 2, 0
    )
    K.append(q // (10 ** lead))
    for a, b in ref["pairs"]:
        ka = ref["bin"](a, X[:, a])
        kb = ref["bin"](b, X[:, b])
        K.append(ka * 1000 + kb)
    return np.stack([k.astype(np.float64) for k in K], axis=1)


def _features_T(Xi, yi, Xv, others, num, cat, seed):
    M = [Xi, Xv] + list(others)
    lens = np.cumsum([0] + [len(Z) for Z in M])
    A = np.vstack(M)

    nlev = {j: len(np.unique(Xi[:, j])) for j in num}
    edges = {
        j: np.unique(np.quantile(Xi[:, j], np.linspace(0.0, 1.0, 21)[1:-1]))
        for j in num
    }
    ref = dict(
        decimal={
            j: bool(np.any(np.abs(Xi[:, j] - np.round(Xi[:, j])) > 1e-6))
            for j in num
        },
        income=max(nlev, key=nlev.get),
        pairs=PAIRS_RAW,
        bin=lambda j, z: (
            np.searchsorted(edges[j], z, side="right")
            if nlev.get(j, 0) > 20
            else np.round(z).astype(np.int64) + 1
        ),
    )

    K = _keys(A, num, cat, ref)
    ni = len(Xi)
    T = np.empty(K.shape, dtype=np.float32)

    yi_int = np.asarray(yi).astype(np.int64)
    bc = np.bincount(yi_int)
    counts = bc[bc > 0]
    min_class = int(counts.min()) if len(counts) else 0
    ns = min(5, min_class)

    if ns >= 2:
        skf = StratifiedKFold(n_splits=ns, shuffle=True, random_state=seed + 4000)
        for a, b in skf.split(Xi, yi_int):
            for j in range(K.shape[1]):
                T[b, j] = _te_fit(K[a, j], yi[a], M_TE)(K[b, j])
    else:
        base = float(np.mean(yi))
        base = np.log(base / (1.0 - base))
        T[:ni, :] = base

    for j in range(K.shape[1]):
        f = _te_fit(K[:ni, j], yi, M_TE)
        T[ni:, j] = f(K[ni:, j])

    return [T[lens[i]:lens[i + 1]] for i in range(len(M))]


def _top_encodings(Ti, yi, k=12):
    y = np.asarray(yi, dtype=np.float64)
    yc = y - y.mean()
    yy = float(np.dot(yc, yc))
    scores = np.zeros(Ti.shape[1], dtype=np.float64)
    if yy <= 1e-30:
        return np.arange(min(k, Ti.shape[1]))
    for j in range(Ti.shape[1]):
        x = Ti[:, j].astype(np.float64)
        xc = x - x.mean()
        xx = float(np.dot(xc, xc))
        if xx > 1e-30:
            scores[j] = abs(float(np.dot(xc, yc))) / np.sqrt(xx * yy)
    order = np.argsort(-scores)
    return order[:min(k, len(order))]


def _standardize_all(ref, arrays):
    mu = ref.mean(axis=0, dtype=np.float64)
    var = ref.var(axis=0, dtype=np.float64)
    sd = np.sqrt(np.maximum(var, 1e-12))
    mu32 = mu.astype(np.float32)
    sd32 = sd.astype(np.float32)
    for A in arrays:
        np.subtract(A, mu32, out=A)
        np.divide(A, sd32, out=A)
        np.clip(A, -5.0, 5.0, out=A)


def _split_inputs(Xi, Xv, others, d):
    Xs = [Xi, Xv] + list(others)
    raw = []
    ev = []
    for X in Xs:
        e = X[:, d:]
        if e.shape[1]:
            e = np.hstack([e, e.sum(axis=1, keepdims=True)])
        raw.append(X[:, :d])
        ev.append(np.asarray(e, dtype=np.float32))
    return raw[0], raw[1], raw[2:], ev[0], ev[1], ev[2:]


def _raw_second(Eb, Tsel, pairs, nsel):
    B = Eb.shape[0]
    m = Eb.shape[1]
    ncol = len(pairs) + m * nsel
    G = np.empty((B, ncol), dtype=np.float32)
    k = 0
    for i, j in pairs:
        np.multiply(Eb[:, i], Eb[:, j], out=G[:, k])
        k += 1
    for i in range(m):
        ei = Eb[:, i]
        for j in range(nsel):
            np.multiply(ei, Tsel[:, j], out=G[:, k])
            k += 1
    return G


def _second_stats(Ti, Ei, top_idx, pairs, block=BLOCK):
    n = len(Ei)
    m = Ei.shape[1]
    nsel = len(top_idx)
    p2 = len(pairs) + m * nsel
    s1 = np.zeros(p2, dtype=np.float64)
    s2 = np.zeros(p2, dtype=np.float64)
    for start in range(0, n, block):
        end = min(start + block, n)
        Eb = Ei[start:end]
        Tsel = Ti[start:end][:, top_idx]
        G = _raw_second(Eb, Tsel, pairs, nsel)
        s1 += G.sum(axis=0, dtype=np.float64)
        np.square(G, out=G)
        s2 += G.sum(axis=0, dtype=np.float64)
    mean = s1 / max(n, 1)
    var = np.maximum(s2 / max(n, 1) - mean * mean, 1e-12)
    sd = np.sqrt(var)
    return mean, sd, p2


def _design_block(Tb, Eb, top_idx, pairs, gmu, gsd):
    B = Tb.shape[0]
    nT = Tb.shape[1]
    m = Eb.shape[1]
    Tsel = Tb[:, top_idx]
    G = _raw_second(Eb, Tsel, pairs, len(top_idx))
    if G.shape[1]:
        np.subtract(G, gmu[None, :].astype(np.float32), out=G)
        np.divide(G, gsd[None, :].astype(np.float32), out=G)
        np.clip(G, -5.0, 5.0, out=G)

    X = np.empty((B, nT + m + G.shape[1] + 1), dtype=np.float32)
    X[:, :nT] = Tb
    X[:, nT:nT + m] = Eb
    X[:, nT + m:-1] = G
    X[:, -1] = 1.0
    return X


def _design_blocks(Tarr, Earr, top_idx, pairs, gmu, gsd, block=BLOCK):
    n = len(Tarr)
    for start in range(0, n, block):
        end = min(start + block, n)
        yield _design_block(
            Tarr[start:end], Earr[start:end], top_idx, pairs, gmu, gsd
        )


def _fit_newton(blocks, y32, beta0, pen, max_iter):
    beta = np.asarray(beta0, dtype=np.float64).copy()
    n = len(y32)
    p = len(beta)

    for _ in range(max_iter):
        bf = beta.astype(np.float32)
        grad = np.zeros(p, dtype=np.float64)
        Hess = np.zeros((p, p), dtype=np.float64)
        off = 0

        for Xb in blocks:
            b = len(Xb)
            yb = y32[off:off + b]
            off += b

            eta = Xb @ bf
            np.clip(eta, -30.0, 30.0, out=eta)
            prob = 1.0 / (1.0 + np.exp(-eta))
            r = prob - yb
            w = prob * (1.0 - prob)

            grad += Xb.T @ r
            WX = Xb * w[:, None]
            Hess += Xb.T @ WX

        grad /= n
        Hess /= n
        grad += pen * beta
        Hess.flat[::p + 1] += pen

        try:
            delta = np.linalg.solve(Hess, -grad)
        except np.linalg.LinAlgError:
            Hess.flat[::p + 1] += 1e-6
            try:
                delta = np.linalg.solve(Hess, -grad)
            except np.linalg.LinAlgError:
                break

        if not np.all(np.isfinite(delta)):
            break

        mx = float(np.max(np.abs(delta)))
        if mx > 8.0:
            delta *= 8.0 / mx

        beta += delta
        if float(np.max(np.abs(delta))) < 1e-4:
            break

    return beta


def _scores(blocks, beta):
    bf = np.asarray(beta, dtype=np.float32)
    vals = [Xb @ bf for Xb in blocks]
    if not vals:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(vals).astype(np.float64)


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    d = max(num + cat) + 1

    Xi_r, Xv_r, others_r, ei, ev, eo = _split_inputs(Xi, Xv, others, d)
    E = [ei, ev] + eo

    T = _features_T(Xi_r, yi, Xv_r, others_r, num, cat, seed)
    top_idx = _top_encodings(T[0], yi, k=12)

    _standardize_all(T[0], T)

    has_evidence = ei.shape[1] > 0
    if has_evidence:
        _standardize_all(E[0], E)
    else:
        E = [t[:, top_idx].copy() for t in T]

    m = E[0].shape[1]
    pairs = [(i, j) for i in range(m) for j in range(i, m)]
    gmu, gsd, p2 = _second_stats(T[0], E[0], top_idx, pairs)

    Xi_blocks = list(
        _design_blocks(T[0], E[0], top_idx, pairs, gmu, gsd)
    )
    Xv_blocks = list(
        _design_blocks(T[1], E[1], top_idx, pairs, gmu, gsd)
    )

    nT = T[0].shape[1]
    first_count = nT + m
    p = first_count + p2 + 1
    y32 = np.asarray(yi, dtype=np.float32)

    beta0 = np.zeros(p, dtype=np.float64)
    base = float(np.mean(yi))
    beta0[-1] = np.log(base / (1.0 - base))

    l1_grid = [1e-3, 1e-4, 1e-5]
    l2_grid = [1e-1, 1e-2, 1e-3, 1e-4]

    beta = beta0
    best_beta = beta0.copy()
    best_auc = -np.inf
    best_l1 = l1_grid[0]
    best_l2 = l2_grid[0]
    first = True

    for row, l1 in enumerate(l1_grid):
        order = l2_grid if row % 2 == 0 else list(reversed(l2_grid))
        for l2 in order:
            pen = np.empty(p, dtype=np.float64)
            pen[:first_count] = l1
            pen[first_count:-1] = l2
            pen[-1] = 0.0

            beta = _fit_newton(
                Xi_blocks, y32, beta, pen, max_iter=(5 if first else 3)
            )
            first = False

            sc = _scores(Xv_blocks, beta)
            try:
                val_auc = float(auc(yv, sc))
            except Exception:
                val_auc = -np.inf

            if best_auc == -np.inf or val_auc > best_auc:
                best_auc = val_auc
                best_beta = beta.copy()
                best_l1 = l1
                best_l2 = l2

    bf = best_beta.astype(np.float32)
    outputs = []
    for k in range(len(others)):
        n = len(others[k])
        pred = np.empty(n, dtype=np.float32)
        off = 0
        for Xb in _design_blocks(
            T[2 + k], E[2 + k], top_idx, pairs, gmu, gsd
        ):
            pred[off:off + len(Xb)] = _sigmoid(Xb @ bf)
            off += len(Xb)
        outputs.append(pred)

    info = dict(
        lam_first=best_l1,
        lam_second=best_l2,
        val_auc=(best_auc if np.isfinite(best_auc) else None),
        n_features=int(p - 1),
        n_encodings=int(nT),
        n_evidence=int(m),
        n_second_degree=int(p2),
        evidence_present=bool(has_evidence),
    )
    return outputs, info
