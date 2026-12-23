"""X-09: X-01 lgb_te plus target encodings of interaction pairs selected inside the fitted rows."""
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

NAME = "x09_pair_te"
PIP = []
KS = (0, 15, 40)


def rank_pairs(codes, y, p, top, max_cells=10000):
    codes = np.asarray(codes)
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    n, d = codes.shape

    g_rows = y - p
    h_rows = p * (1.0 - p)

    # Codes are small non-negative integers; possible cell count is capped.
    cards = [int(codes[:, j].max()) + 1 for j in range(d)]
    out = []

    for i in range(d):
        ni = cards[i]
        if ni <= 1:
            continue
        ci = codes[:, i].astype(np.int64, copy=False)

        for j in range(i + 1, d):
            nj = cards[j]
            if nj <= 1:
                continue
            if ni * nj > max_cells:
                continue

            cj = codes[:, j].astype(np.int64, copy=False)
            idx = ci * nj + cj

            # g and h per cell
            G = np.bincount(idx, weights=g_rows, minlength=ni * nj).reshape(ni, nj)
            H = np.bincount(idx, weights=h_rows, minlength=ni * nj).reshape(ni, nj)

            # Cells with zero binomial information cannot enter the score.
            active = H > 1e-12
            m_obs = int(active.sum())
            if m_obs == 0:
                continue

            G = np.where(active, G, 0.0)
            H = np.where(active, H, 0.0)

            # Rank of the row+column nuisance design on the observed support.
            rr, cc = np.nonzero(active)
            nr = np.unique(rr).size
            nc = np.unique(cc).size

            parent = np.arange(ni + nj, dtype=np.int64)

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            comps = nr + nc
            for r0, c0 in zip(rr.tolist(), cc.tolist()):
                a = find(r0)
                b = find(ni + c0)
                if a != b:
                    parent[b] = a
                    comps -= 1

            df = m_obs - nr - nc + comps
            if df <= 0:
                continue

            # Weighted fit of G_c = H_c * (alpha_row + beta_col), i.e.
            # least squares in the score metric sum (G-H(alpha+beta))^2/H.
            den_r = H.sum(axis=1)
            den_c = H.sum(axis=0)
            alpha = np.zeros(ni, dtype=np.float64)
            beta = np.zeros(nj, dtype=np.float64)

            for _ in range(50):
                old_a = alpha.copy()
                old_b = beta.copy()

                num_r = G.sum(axis=1) - H.dot(beta)
                alpha = np.zeros_like(alpha)
                np.divide(num_r, den_r, out=alpha, where=den_r > 0)

                num_c = G.sum(axis=0) - H.T.dot(alpha)
                beta = np.zeros_like(beta)
                np.divide(num_c, den_c, out=beta, where=den_c > 0)

                scale = 1.0 + max(
                    np.max(np.abs(alpha)) if ni else 0.0,
                    np.max(np.abs(beta)) if nj else 0.0,
                )
                change = max(
                    np.max(np.abs(alpha - old_a)) if ni else 0.0,
                    np.max(np.abs(beta - old_b)) if nj else 0.0,
                )
                if change <= 1e-12 * scale:
                    break

            fitted = H * (alpha[:, None] + beta[None, :])
            resid = np.where(active, G - fitted, 0.0)
            S = float(np.sum(np.where(active, resid * resid / np.where(active, H, 1.0), 0.0)))

            # Chi-square score statistic standardized to a comparable z scale.
            z = (S - df) / np.sqrt(2.0 * df)
            out.append((i, j, float(z)))

    out.sort(key=lambda t: t[2], reverse=True)
    return out[:top]


def _te(x, y, m):
    v, inv = np.unique(x, return_inverse=True)
    n, s, pr = np.bincount(inv), np.bincount(inv, weights=y), y.mean()
    p = (s + m * pr) / (n + m)
    lo, base = np.log(p / (1 - p)), np.log(pr / (1 - pr))

    def f(z):
        i = np.minimum(np.searchsorted(v, z), len(v) - 1)
        return np.where(v[i] == z, lo[i], base).astype(np.float32)
    return f


def _encode(C, y, others, m, seed):
    """Cross-fitted encodings for the fitted rows, full tables for all other rows."""
    tr, outs = np.empty(C.shape, np.float32), [np.empty(O.shape, np.float32) for O in others]
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(C, y):
        for j in range(C.shape[1]):
            tr[b, j] = _te(C[a, j], y[a], m)(C[b, j])
    for j in range(C.shape[1]):
        f = _te(C[:, j], y, m)
        for O, o in zip(others, outs):
            o[:, j] = f(O[:, j])
    return tr, outs


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    M = [Xv] + others
    ti, tm = _encode(Xi, yi, M, 20.0, seed + 11)
    edges = {j: np.unique(np.quantile(Xi[:, j], np.linspace(0, 1, 17)[1:-1])) for j in num}
    B = [np.stack([np.searchsorted(edges[j], X[:, j], side="right") if j in edges else X[:, j].astype(int) + 1
                   for j in range(X.shape[1])], 1) for X in [Xi] + M]
    add = LogisticRegression(C=1.0, max_iter=200).fit(ti, yi)
    p = np.clip(add.predict_proba(ti)[:, 1], 1e-6, 1 - 1e-6)
    pairs = [t[:2] for t in rank_pairs(B[0], yi, p, max(KS))]
    P = [np.stack([b[:, i] * 1000 + b[:, j] for i, j in pairs], 1) for b in B]
    qi, qm = _encode(P[0], yi, P[1:], 50.0, seed + 12)
    par = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=15, max_depth=4, bagging_fraction=0.8,
               bagging_freq=1, feature_fraction=0.6, lambda_l2=5.0, seed=seed, verbose=-1)
    best = None
    for K in KS:
        Z = [np.hstack([X, t, q[:, :K]]).astype(np.float32) for X, t, q in zip([Xi] + M, [ti] + tm, [qi] + qm)]
        d = lgb.Dataset(Z[0], yi, categorical_feature=cat)
        m = lgb.train(par, d, 2500, valid_sets=[lgb.Dataset(Z[1], yv, reference=d)], callbacks=[lgb.early_stopping(100, verbose=False)])
        s = auc(yv, m.predict(Z[1]))
        if best is None or s > best[0]:
            best = (s, K, m.best_iteration, [m.predict(z) for z in Z[2:]])
    return best[3], dict(K=best[1], best_iteration=best[2], pairs=" ".join(f"{i}x{j}" for i, j in pairs[:12]))
