import numpy as np
from sklearn.linear_model import LogisticRegression

NAME = "X07_LLR_LOGIT"
PIP = []

NB = 12
NF = 5
M_SINGLE = 20.0
M_PAIR = 50.0

def _llr(c1, c0, n1, n0, m):
    n1 = float(n1)
    n0 = float(n0)
    n = n1 + n0
    if n <= 0.0 or n1 <= 0.0 or n0 <= 0.0:
        return np.zeros_like(c1, dtype=np.float32)
    prior1 = n1 / n
    prior0 = n0 / n
    num = c1 + m * prior1
    den = c0 + m * prior0
    out = np.log(np.maximum(num, 1e-12) / np.maximum(den, 1e-12)) - np.log(n1 / n0)
    return out.astype(np.float32)

def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    # No early stopping here, so the inner validation rows join the fit (review D1-111).
    Xi, yi = np.vstack([Xi, Xv]), np.concatenate([yi, yv])
    Xi = np.asarray(Xi, dtype=np.float64)
    Xv = np.asarray(Xv, dtype=np.float64)
    Xs = [Xi, Xv] + [np.asarray(o, dtype=np.float64) for o in others]
    y = np.asarray(yi).astype(np.int8)
    n, d = Xi.shape
    mlen = len(Xs)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    fold = np.empty(n, np.int8)
    fold[perm] = (np.arange(n) % NF).astype(np.int8)
    val_idx = [np.where(fold == f)[0] for f in range(NF)]
    tr_idx = [np.where(fold != f)[0] for f in range(NF)]
    ytr = [y[idx] for idx in tr_idx]
    n1f = [int(yy.sum()) for yy in ytr]
    n0f = [len(yy) - n1f[f] for f, yy in enumerate(ytr)]
    n1 = int(y.sum())
    n0 = n - n1

    cat_set = set(cat)
    co = [[None] * d for _ in range(mlen)]
    ex = [[None] * d for _ in range(mlen)]
    Ks = [0] * d
    B = [0] * d

    for c in range(d):
        x = Xi[:, c]
        uniq, inv = np.unique(x, return_inverse=True)
        K = len(uniq)
        Ks[c] = K
        ex[0][c] = inv.astype(np.int32)
        for mi in range(1, mlen):
            v = Xs[mi][:, c]
            pos = np.searchsorted(uniq, v)
            posc = np.minimum(pos, len(uniq) - 1)
            ok = (pos < len(uniq)) & (uniq[posc] == v)
            ex[mi][c] = np.where(ok, pos, -1).astype(np.int32)

        if c in cat_set:
            B[c] = K + 1
            cdtype = np.int8 if B[c] <= 127 else (np.int16 if B[c] <= 32767 else np.int32)
            co[0][c] = ex[0][c].astype(cdtype)
            for mi in range(1, mlen):
                e = ex[mi][c]
                co[mi][c] = np.where(e >= 0, e, K).astype(cdtype)
        else:
            q = np.quantile(x, np.linspace(0, 1, NB + 1)[1:-1])
            edges = np.unique(q)
            B[c] = len(edges) + 1
            cdtype = np.int8 if B[c] <= 127 else (np.int16 if B[c] <= 32767 else np.int32)
            for mi in range(mlen):
                co[mi][c] = np.digitize(Xs[mi][:, c], edges).astype(cdtype)

    npair = d * (d - 1) // 2
    F = [np.zeros((X.shape[0], 2 * d + npair), dtype=np.float32) for X in Xs]

    # Exact-value single-column LLRs, cross-fitted for Xi and full-Xi tables elsewhere.
    for c in range(d):
        K = Ks[c]
        ids0 = ex[0][c]
        for f in range(NF):
            tr = tr_idx[f]
            va = val_idx[f]
            yy = ytr[f]
            ids = ids0[tr]
            c1 = np.bincount(ids[yy == 1], minlength=K)
            c0 = np.bincount(ids[yy == 0], minlength=K)
            tab = _llr(c1, c0, n1f[f], n0f[f], M_SINGLE)
            v = tab[ids0[va]]
            F[0][va, c] = v
            F[0][va, d + c] = v * v
        c1 = np.bincount(ids0[y == 1], minlength=K)
        c0 = np.bincount(ids0[y == 0], minlength=K)
        tab = _llr(c1, c0, n1, n0, M_SINGLE)
        for mi in range(1, mlen):
            ids = ex[mi][c]
            v = np.where(ids >= 0, tab[np.maximum(ids, 0)], 0.0).astype(np.float32)
            F[mi][:, c] = v
            F[mi][:, d + c] = v * v

    # Coarse-bin single-column LLR tables for pair residualization.
    cs = [[None] * d for _ in range(NF)]
    csf = [None] * d
    for c in range(d):
        b0 = co[0][c]
        Bc = B[c]
        for f in range(NF):
            tr = tr_idx[f]
            yy = ytr[f]
            b = b0[tr]
            c1 = np.bincount(b[yy == 1], minlength=Bc)
            c0 = np.bincount(b[yy == 0], minlength=Bc)
            cs[f][c] = _llr(c1, c0, n1f[f], n0f[f], M_SINGLE)
        c1 = np.bincount(b0[y == 1], minlength=Bc)
        c0 = np.bincount(b0[y == 0], minlength=Bc)
        csf[c] = _llr(c1, c0, n1, n0, M_SINGLE)

    # Pair LLR residuals on coarse bins: joint LLR minus the two coarse single terms.
    col = 2 * d
    for i in range(d):
        Bi = B[i]
        bi0 = co[0][i].astype(np.int32)
        for j in range(i + 1, d):
            Bj = B[j]
            bj0 = co[0][j]
            key0 = bi0 * Bj + bj0
            size = Bi * Bj
            for f in range(NF):
                tr = tr_idx[f]
                va = val_idx[f]
                yy = ytr[f]
                kk = key0[tr]
                c1 = np.bincount(kk[yy == 1], minlength=size)
                c0 = np.bincount(kk[yy == 0], minlength=size)
                jt = _llr(c1, c0, n1f[f], n0f[f], M_PAIR)
                res = jt[key0[va]] - cs[f][i][co[0][i][va]] - cs[f][j][co[0][j][va]]
                F[0][va, col] = res.astype(np.float32)
            c1 = np.bincount(key0[y == 1], minlength=size)
            c0 = np.bincount(key0[y == 0], minlength=size)
            jt = _llr(c1, c0, n1, n0, M_PAIR)
            for mi in range(1, mlen):
                bi = co[mi][i]
                bj = co[mi][j]
                key = bi.astype(np.int32) * Bj + bj
                res = jt[key] - csf[i][bi] - csf[j][bj]
                F[mi][:, col] = res.astype(np.float32)
            col += 1

    mu = F[0].mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = F[0].std(axis=0, dtype=np.float64).astype(np.float32)
    sd[sd < 1e-6] = 1.0
    for mi in range(mlen):
        F[mi] -= mu
        F[mi] /= sd

    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=150, tol=1e-4)
    clf.fit(F[0], y)
    probs = [clf.predict_proba(F[mi])[:, 1] for mi in range(2, mlen)]
    info = {"n_iter": int(clf.n_iter_[0]), "n_features": int(F[0].shape[1])}
    return probs, info
