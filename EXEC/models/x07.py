import numpy as np
from sklearn.linear_model import LogisticRegression

NAME = "X07_LLR_LOGIT"
PIP = []

NB = 12
NF = 5
A = 1.0

def _llr(c1, c0, n1, n0, K, a=A):
    n = n1 + n0
    pg = (c1 + c0 + 1.0) / (n + K)
    r1 = c1 / max(n1, 1) + a * pg
    r0 = c0 / max(n0, 1) + a * pg
    return np.log(np.maximum(r1, 1e-12) / np.maximum(r0, 1e-12)).astype(np.float32)

def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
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

    for c in range(d):
        x = Xi[:, c]
        if c in cat_set:
            edges = None
            def binfun(v):
                return np.where(v < 0, 0, np.clip(v + 1.0, 1.0, 11.0)).astype(np.int8)
        else:
            q = np.quantile(x, np.linspace(0, 1, NB + 1)[1:-1])
            edges = np.unique(q)
            def binfun(v):
                return np.digitize(v, edges).astype(np.int8)
        for mi, X in enumerate(Xs):
            co[mi][c] = binfun(X[:, c])
        uniq, inv = np.unique(x, return_inverse=True)
        Ks[c] = len(uniq)
        ex[0][c] = inv.astype(np.int32)
        for mi in range(1, mlen):
            v = Xs[mi][:, c]
            pos = np.searchsorted(uniq, v)
            posc = np.minimum(pos, len(uniq) - 1)
            ok = (pos < len(uniq)) & (uniq[posc] == v)
            ex[mi][c] = np.where(ok, pos, -1).astype(np.int32)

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
            tab = _llr(c1, c0, n1f[f], n0f[f], K)
            v = tab[ids0[va]]
            F[0][va, c] = v
            F[0][va, d + c] = v * v
        c1 = np.bincount(ids0[y == 1], minlength=K)
        c0 = np.bincount(ids0[y == 0], minlength=K)
        tab = _llr(c1, c0, n1, n0, K)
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
        for f in range(NF):
            tr = tr_idx[f]
            yy = ytr[f]
            b = b0[tr]
            c1 = np.bincount(b[yy == 1], minlength=NB)
            c0 = np.bincount(b[yy == 0], minlength=NB)
            cs[f][c] = _llr(c1, c0, n1f[f], n0f[f], NB)
        c1 = np.bincount(b0[y == 1], minlength=NB)
        c0 = np.bincount(b0[y == 0], minlength=NB)
        csf[c] = _llr(c1, c0, n1, n0, NB)

    # Pair LLR residuals on coarse bins: joint LLR minus the two coarse single terms.
    col = 2 * d
    for i in range(d):
        bi0 = co[0][i].astype(np.int16)
        for j in range(i + 1, d):
            bj0 = co[0][j].astype(np.int16)
            key0 = bi0 * NB + bj0
            for f in range(NF):
                tr = tr_idx[f]
                va = val_idx[f]
                yy = ytr[f]
                kk = key0[tr]
                c1 = np.bincount(kk[yy == 1], minlength=NB * NB)
                c0 = np.bincount(kk[yy == 0], minlength=NB * NB)
                jt = _llr(c1, c0, n1f[f], n0f[f], NB * NB)
                res = jt[key0[va]] - cs[f][i][co[0][i][va]] - cs[f][j][co[0][j][va]]
                F[0][va, col] = res.astype(np.float32)
            c1 = np.bincount(key0[y == 1], minlength=NB * NB)
            c0 = np.bincount(key0[y == 0], minlength=NB * NB)
            jt = _llr(c1, c0, n1, n0, NB * NB)
            for mi in range(1, mlen):
                bi = co[mi][i]
                bj = co[mi][j]
                key = bi.astype(np.int16) * NB + bj.astype(np.int16)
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
