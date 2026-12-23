import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

NAME = "x14_subspace6"
PIP = []


def rank_pairs(codes, y, p, top, max_cells=10000):
    C = np.asarray(codes); y = np.asarray(y, float); p = np.asarray(p, float)
    g = y - p; h = p * (1.0 - p); n, d = C.shape
    card = [int(C[:, j].max()) + 1 for j in range(d)]; out = []
    for i in range(d):
        ni = card[i]
        if ni <= 1: continue
        ci = C[:, i].astype(np.int64, copy=False)
        for j in range(i + 1, d):
            nj = card[j]
            if nj <= 1 or ni * nj > max_cells: continue
            cj = C[:, j].astype(np.int64, copy=False); idx = ci * nj + cj
            G = np.bincount(idx, weights=g, minlength=ni * nj).reshape(ni, nj)
            H = np.bincount(idx, weights=h, minlength=ni * nj).reshape(ni, nj)
            act = H > 1e-12; m = int(act.sum())
            if m == 0: continue
            G = np.where(act, G, 0.0); H = np.where(act, H, 0.0)
            rr, cc = np.nonzero(act); nr = np.unique(rr).size; nc = np.unique(cc).size
            par = np.arange(ni + nj)
            def find(x):
                while par[x] != x:
                    par[x] = par[par[x]]; x = par[x]
                return x
            comps = nr + nc
            for r0, c0 in zip(rr.tolist(), cc.tolist()):
                a = find(r0); b = find(ni + c0)
                if a != b: par[b] = a; comps -= 1
            df = m - nr - nc + comps
            if df <= 0: continue
            dr = H.sum(1); dc = H.sum(0); al = np.zeros(ni); be = np.zeros(nj)
            for _ in range(50):
                a0, b0 = al.copy(), be.copy()
                nrw = G.sum(1) - H.dot(be); al = np.zeros(ni)
                np.divide(nrw, dr, out=al, where=dr > 0)
                ncw = G.sum(0) - H.T.dot(al); be = np.zeros(nj)
                np.divide(ncw, dc, out=be, where=dc > 0)
                if np.max(np.abs(al - a0)) + np.max(np.abs(be - b0)) <= 1e-11 * (
                    1.0 + np.max(np.abs(al)) + np.max(np.abs(be))
                ): break
            res = G - H * (al[:, None] + be[None, :])
            S = float(np.sum(np.where(act, res * res / np.where(act, H, 1.0), 0.0)))
            out.append((i, j, float((S - df) / np.sqrt(2.0 * df))))
    out.sort(key=lambda t: t[2], reverse=True); return out[:top]


def _te(x, y, m):
    v, iv = np.unique(x, return_inverse=True)
    n = np.bincount(iv); s = np.bincount(iv, weights=y); pr = y.mean()
    p = (s + m * pr) / (n + m)
    lo = np.log(p / (1.0 - p)); base = np.log(pr / (1.0 - pr))
    def f(z):
        z = np.asarray(z); i = np.clip(np.searchsorted(v, z), 0, len(v) - 1)
        return np.where(v[i] == z, lo[i], base).astype(np.float32)
    return f


def _enc(C, y, others, m, seed):
    tr = np.empty(C.shape, np.float32)
    out = [np.empty(o.shape, np.float32) for o in others]
    if C.shape[1] == 0: return tr, out
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(C, y):
        for j in range(C.shape[1]):
            tr[b, j] = _te(C[a, j], y[a], m)(C[b, j])
    for j in range(C.shape[1]):
        f = _te(C[:, j], y, m)
        for o, z in zip(out, others): o[:, j] = f(z[:, j])
    return tr, out


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    M = [Xv] + list(others); A = [Xi] + M; D = Xi.shape[1]; cs = set(cat)
    ti, tm = _enc(Xi, yi, M, 20.0, seed + 11)
    qs = np.linspace(0.0, 1.0, 17)[1:-1]
    edges = {j: np.unique(np.quantile(Xi[:, j], qs)) for j in num}
    def mkB(X):
        c = [np.searchsorted(edges[j], X[:, j], side="right").astype(np.int64)
             if j in edges else X[:, j].astype(np.int64) + 1 for j in range(D)]
        return np.column_stack(c)
    B = [mkB(X) for X in A]
    lr = LogisticRegression(C=1.0, max_iter=100).fit(ti, yi)
    p = np.clip(lr.predict_proba(ti)[:, 1], 1e-6, 1.0 - 1e-6)
    rng = np.random.default_rng(seed + 101)
    out = [np.zeros(X.shape[0]) for X in others]; info = []
    h = (D + 1) // 2
    par = dict(objective="binary", metric="auc", learning_rate=0.05, num_leaves=15,
               max_depth=4, bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.7,
               lambda_l2=5.0, num_threads=4, verbose=-1)
    for k in range(6):
        sel = np.sort(rng.choice(D, h, replace=False)); Bs = B[0][:, sel]
        pairs = [(i, j) for i, j, _ in rank_pairs(Bs, yi, p, 10)]
        if pairs:
            P = [np.column_stack([(b[:, sel[i]] << 32) + b[:, sel[j]]
                                  for i, j in pairs]).astype(np.int64) for b in B]
            qi, qm = _enc(P[0], yi, P[1:], 50.0, seed + 12 + k)
        else:
            qi = np.empty((len(yi), 0), np.float32)
            qm = [np.empty((X.shape[0], 0), np.float32) for X in A[1:]]
        Ts = [ti] + tm; Qs = [qi] + qm; Z = []
        for X, T, Q in zip(A, Ts, Qs):
            raw = np.column_stack([X[:, j] + 1.0 if j in cs else X[:, j] for j in sel])
            parts = [raw, T[:, sel]]
            if Q.shape[1]: parts.append(Q)
            Z.append(np.hstack(parts).astype(np.float32))
        cp = [u for u, j in enumerate(sel) if j in cs]
        dt = lgb.Dataset(Z[0], yi, categorical_feature=cp)
        dv = lgb.Dataset(Z[1], yv, reference=dt)
        pp = dict(par); pp.update(seed=seed + k, bagging_seed=seed + k + 1,
                                  feature_fraction_seed=seed + k + 2)
        m = lgb.train(pp, dt, 2000, valid_sets=[dv],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        for u, z in enumerate(Z[2:]):
            out[u] += m.predict(z, num_iteration=m.best_iteration)
        info.append(int(m.best_iteration))
    return [x / 6.0 for x in out], {
        "best_iterations": info, "mean_best_iteration": float(np.mean(info))
    }
