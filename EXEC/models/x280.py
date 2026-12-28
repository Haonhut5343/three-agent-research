"""X-280: X-270 with priors that cost fewer parameters. (1) Main effects also as steps of several widths with two shifts, so a smooth curve needs few free values.
(2) Every pair of columns gets a 4 by 4 table, all 351 tables share ONE variance: many weak interactions, shrunk together. (3) Found pairs also as 5 by 5 table.
Everything else as in X-270: found pairs from the residuals of the training rows, all variances from the evidence fixed point, no holdout, no tuning on scored rows.
The Gram matrices are summed in float64: with float32 the first run stopped with a matrix that was not positive.
"""
import numba as nb
from scipy.linalg import cho_factor, cho_solve, lapack

NAME = "x280_bayes_multiscale"
PIP = []
PAIRS, ROUNDS2 = 60, 4 if os.environ.get("GENTF_FAST") == "1" else 9
ROUNDS = 5 if os.environ.get("GENTF_FAST") == "1" else 20


@nb.njit(parallel=True, fastmath=True)
def _gram(C, Z, w, p, q, threads):
    """X'WX for one-hot codes C (columns already shifted) and a few dense columns Z behind them. Upper part of the one-hot block only."""
    n, k = C.shape; acc = np.zeros((threads, p + q, p + q), np.float64); step = (n + threads - 1) // threads
    for t in nb.prange(threads):
        A = acc[t]
        for i in range(t * step, min(n, (t + 1) * step)):
            v = w[i]
            for a in range(k):
                r = A[C[i, a]]
                for b in range(a, k):
                    r[C[i, b]] += v
                for b in range(q):
                    r[p + b] += v * Z[i, b]
            for a in range(q):
                r = A[p + a]; u = v * Z[i, a]
                for b in range(a, q):
                    r[p + b] += u * Z[i, b]
    out = np.zeros((p + q, p + q), np.float64)
    for r in nb.prange(p + q):
        for t in range(threads):
            for c in range(p + q):
                out[r, c] += acc[t, r, c]
    return out


@nb.njit(parallel=True, fastmath=True)
def _eta(C, Z, beta, p):
    n, k = C.shape; o = np.empty(n, np.float64)
    for i in nb.prange(n):
        s = 0.0
        for a in range(k):
            s += beta[C[i, a]]
        for a in range(Z.shape[1]):
            s += beta[p + a] * Z[i, a]
        o[i] = s
    return o


@nb.njit(parallel=True, fastmath=True)
def _gramv(C, V, w, p, threads):
    """X'WX when every row has one entry V[i, a] in column C[i, a] for every block a. Upper part."""
    n, k = C.shape; acc = np.zeros((threads, p, p), np.float64); step = (n + threads - 1) // threads
    for t in nb.prange(threads):
        A = acc[t]
        for i in range(t * step, min(n, (t + 1) * step)):
            for a in range(k):
                r = A[C[i, a]]; u = w[i] * V[i, a]
                for b in range(a, k):
                    r[C[i, b]] += u * V[i, b]
    out = np.zeros((p, p), np.float64)
    for r in nb.prange(p):
        for t in range(threads):
            for c in range(p):
                out[r, c] += acc[t, r, c]
    return out


@nb.njit(parallel=True, fastmath=True)
def _etav(C, V, beta):
    n, k = C.shape; o = np.empty(n, np.float64)
    for i in nb.prange(n):
        s = 0.0
        for a in range(k):
            s += beta[C[i, a]] * V[i, a]
        o[i] = s
    return o


class Readings:
    """Label-free codes. Levels from the training rows, an unseen level has no effect."""

    def fit(self, X, num, cat):
        self.num, self.cat, self.k = list(num), list(cat), X.shape[1]; self.kind = {}
        for j in num:
            lv = len(np.unique(X[:, j])); dec = bool(np.any(np.abs(X[:, j] - np.round(X[:, j])) > 1e-6)); self.kind[j] = "decimal" if dec else "long" if lv > 1000 else "whole" if lv > 12 else "few"
        self.cut = {j: np.unique(np.quantile(X[:, j], np.linspace(0, 1, 11)[1:-1])) for j in num}; self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.names, self.owner, raw = [], [], []
        for j, name, v in self.raw(X):
            self.names.append(name); self.owner.append(j); raw.append(v)
        self.levels = [np.unique(v) for v in raw]; self.size = [len(u) + 1 for u in self.levels]; self.off = np.concatenate([[0], np.cumsum(self.size)]).astype(np.int64)
        return self

    def raw(self, X):
        for j in range(self.k):
            x = X[:, j]
            if j not in self.kind:
                yield j, f"{j} level", np.round(x).astype(np.int64); continue
            t = np.round(x * 10).astype(np.int64); kind = self.kind[j]; yield j, f"{j} exact", t
            if kind != "few":
                yield j, f"{j} groups", np.searchsorted(self.cut[j], x, side="right")
                for w in {"decimal": (5, 20, 30), "whole": (30, 50, 100), "long": (200, 500, 1000, 2500, 5000)}[kind]:  # in tenths, two shifts each: smooth effects cost few parameters
                    for h in (0, w // 2):
                        yield j, f"{j} width {w}+{h}", (t + h) // w
            if kind == "decimal":
                yield j, f"{j} whole", t // 10; yield j, f"{j} digit", t % 10
            if kind == "whole":
                yield j, f"{j} tens", t // 100; yield j, f"{j} ones", t // 10 % 10
            if kind == "long":
                v = np.maximum(t // 10, 0); ten = 10 ** np.maximum(np.floor(np.log10(np.maximum(v, 1))).astype(np.int64) - 2, 0)
                yield j, f"{j} lead3", v // ten + 10000 * ten; yield j, f"{j} rest", v % ten + 10000 * ten; yield j, f"{j} hundreds", v // 100; yield j, f"{j} last2", v % 100; yield j, f"{j} last1", v % 10; yield j, f"{j} lead1", v // (ten * 100) + 100 * ten

    def codes(self, X):
        C = np.empty((len(X), len(self.names)), np.int32)
        for b, (_, _, v) in enumerate(self.raw(X)):
            u = self.levels[b]; i = np.clip(np.searchsorted(u, v), 0, len(u) - 1); C[:, b] = np.where(u[i] == v, i, len(u)) + self.off[b]
        return C

    def dense(self, X):
        return np.hstack([((X[:, self.num] - self.mu[self.num]) / self.sd[self.num]), np.ones((len(X), 1))]).astype(np.float32)


def _solve(H, g):
    d0 = np.diag(H).copy()
    for jitter in (0.0, 1.0, 10.0, 100.0):  # printed when used, so a rescue is never silent
        try:
            A = H.copy(); A[np.arange(len(A)), np.arange(len(A))] = d0 + jitter; c = cho_factor(A, lower=False, overwrite_a=True, check_finite=False); break
        except np.linalg.LinAlgError:
            print("  not positive with jitter", jitter, flush=True)
    d = cho_solve(c, g, check_finite=False); inv, _ = lapack.dpotri(c[0], lower=0, overwrite_c=True); return d, np.diag(inv).copy()


def _fit(C, Z, y, group, lam, free, rounds, offset=None, learn=True):
    """Newton steps and variance updates together. group: block of every coefficient, -1 for the unpenalised ones."""
    p = int(C.max()) + 1 if C.shape[1] else 0; q = Z.shape[1]; p = max(p, len(group) - q); threads = max(1, min(4, os.cpu_count() or 1)); nb.set_num_threads(min(threads, nb.config.NUMBA_NUM_THREADS))
    beta = np.zeros(p + q); beta[-1] = 0.0 if offset is not None else np.log(y.mean() / (1 - y.mean())); off = 0.0 if offset is None else offset; K = np.bincount(group[group >= 0], minlength=len(lam)).astype(float)
    for it in range(rounds):
        e = np.clip(_eta(C, Z, beta, p) + off, -30, 30); m = 1 / (1 + np.exp(-e)); w = (m * (1 - m)).astype(np.float32); r = y - m
        g = np.concatenate([sum(np.bincount(C[:, b], r, p) for b in range(C.shape[1])) if C.shape[1] else np.zeros(p), Z.T.astype(np.float64) @ r]); H = _gram(C, Z, w, p, q, threads); H = np.triu(H) + np.triu(H, 1).T
        pen = np.where(group >= 0, lam[np.maximum(group, 0)], free); g -= pen * beta; H[np.arange(p + q), np.arange(p + q)] += pen; d, dv = _solve(H, g); d *= min(1.0, 3.0 / max(np.abs(d).max(), 1e-12)); beta = beta + d
        if learn and 1 <= it < rounds - 2:  # the last two steps run with fixed variances
            t, s = group >= 0, np.zeros(len(lam)); edf = np.maximum(K - lam * np.bincount(group[t], dv[t], len(lam)), 1e-3); s = np.bincount(group[t], beta[t] ** 2, len(lam)); lam = np.clip(edf / np.maximum(s, 1e-12), 1.0, 1e7)
    edf = K - lam * np.bincount(group[group >= 0], dv[group >= 0], len(lam)); return beta, lam, edf, float(np.abs(d).max())


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    X, y = np.vstack([Xi, Xv]), np.concatenate([np.asarray(yi).ravel(), np.asarray(yv).ravel()]).astype(np.float64); R = Readings().fit(X, num, cat); C, Z = R.codes(X), R.dense(X)
    p, nb_ = int(R.off[-1]), len(R.names); group = np.concatenate([np.repeat(np.arange(nb_), R.size), np.full(len(num), nb_), [-1]]).astype(np.int64)
    beta, lam, edf, last = _fit(C, Z, y, group, np.full(nb_ + 1, 100.0), 10.0, ROUNDS)

    def scores(C, Z):  # one score per column
        S = np.zeros((len(C), R.k), np.float64)
        for b, j in enumerate(R.owner):
            S[:, j] += beta[C[:, b]]
        for a, j in enumerate(num):
            S[:, j] += beta[p + a] * Z[:, a]
        return S

    S = scores(C, Z); base = beta[-1]; e1 = S.sum(1) + base; threads = max(1, min(4, os.cpu_count() or 1))
    grp = {j: (lambda x, j=j: np.searchsorted(R.cut[j], x, side="right")) if j in R.kind and R.kind[j] != "few" else (lambda x, u=np.unique(X[:, j]): np.clip(np.searchsorted(u, x), 0, len(u) - 1)) for j in range(R.k)}
    size = {j: int(grp[j](X[:, j]).max()) + 1 for j in range(R.k)}; isnum = set(num); zc = lambda x, j: np.clip((x - R.mu[j]) / R.sd[j], -4, 4).astype(np.float32)
    m = 1 / (1 + np.exp(-e1)); r, v = y - m, m * (1 - m); g = {j: grp[j](X[:, j]).astype(np.int32) for j in range(R.k)}; z_ = {j: zc(X[:, j], j) for j in num}; found = []

    def stat(code, k, u=None):
        a, b = np.bincount(code, r if u is None else r * u, k), np.bincount(code, v if u is None else v * u * u, k); ok = b > 3; return ((a[ok] ** 2 / b[ok]).sum() - ok.sum()) / np.sqrt(2 * max(1, ok.sum()))

    for i in range(R.k):
        for j in range(i + 1, R.k):
            q = [stat(g[i] * size[j] + g[j], size[i] * size[j])] + ([stat(g[i], size[i], z_[j])] if j in isnum else []) + ([stat(g[j], size[j], z_[i])] if i in isnum else []); found.append((max(q), i, j))
    found = sorted([f for f in found if f[0] > 2.0], reverse=True)[:PAIRS]; del g, z_

    def design(X):
        g, z_ = {j: grp[j](X[:, j]).astype(np.int32) for j in range(R.k)}, {j: zc(X[:, j], j) for j in num}; one, C2, V2, blocks, at = np.ones(len(X), np.float32), [np.zeros(len(X), np.int32)], [np.ones(len(X), np.float32)], [("const", 1)], 1

        def put(name, code, k, val):
            nonlocal at
            C2.append((code + at).astype(np.int32)); V2.append(val); blocks.append((name, k)); at += k
        for j in range(R.k):
            put(f"main {j}", g[j], size[j], one)
            if j in isnum:
                put("slope", np.zeros(len(X), np.int32), 1, z_[j])
        q = {j: g[j] * 4 // size[j] if size[j] > 4 else g[j] for j in range(R.k)}
        for i in range(R.k):
            for j in range(i + 1, R.k):
                put("all pairs", q[i] * 4 + q[j], 16, one)
        q = {j: g[j] * 5 // size[j] if size[j] > 8 else g[j] for j in range(R.k)}; qs = {j: 5 if size[j] > 8 else size[j] for j in range(R.k)}
        for _, i, j in found:
            if size[i] > 8 or size[j] > 8:
                put(f"{i}x{j} coarse", q[i] * qs[j] + q[j], qs[i] * qs[j], one)
            put(f"{i}x{j} table", g[i] * size[j] + g[j], size[i] * size[j], one)
            if j in isnum:
                put(f"{i}x{j} slope of {j}", g[i], size[i], z_[j])
            if i in isnum:
                put(f"{i}x{j} slope of {i}", g[j], size[j], z_[i])
            if i in isnum and j in isnum:
                put("product", np.zeros(len(X), np.int32), 1, z_[i] * z_[j])
        return np.ascontiguousarray(np.stack(C2, 1)), np.ascontiguousarray(np.stack(V2, 1)), blocks

    C2, V2, blocks = design(X); p2 = sum(k for _, k in blocks); uniq = {}; group2 = np.concatenate([np.full(k, -1 if n == "const" else uniq.setdefault(n, len(uniq))) for n, k in blocks]); K2 = np.bincount(group2[1:], minlength=len(uniq)).astype(float); lam2, b2 = np.full(len(uniq), 300.0), np.zeros(p2); lam2[uniq["all pairs"]] = 3000.0; t = group2 >= 0
    nb.set_num_threads(min(threads, nb.config.NUMBA_NUM_THREADS))
    for it in range(ROUNDS2):
        m = 1 / (1 + np.exp(-np.clip(e1 + _etav(C2, V2, b2), -30, 30))); w = (m * (1 - m)).astype(np.float32); r = y - m; gr = np.zeros(p2)
        for a in range(C2.shape[1]):
            gr += np.bincount(C2[:, a], r * V2[:, a], p2)
        H = _gramv(C2, V2, w, p2, threads); H = np.triu(H) + np.triu(H, 1).T; pen = np.where(t, lam2[np.maximum(group2, 0)], 10.0); H[np.arange(p2), np.arange(p2)] += pen + 1e-6; d, dv = _solve(H, gr - pen * b2); d *= min(1.0, 3.0 / max(np.abs(d).max(), 1e-12)); b2 = b2 + d
        ed2 = K2 - lam2 * np.bincount(group2[t], dv[t], len(uniq))
        if 1 <= it < ROUNDS2 - 2:
            lam2 = np.clip(np.maximum(ed2, 1e-3) / np.maximum(np.bincount(group2[t], b2[t] ** 2, len(uniq)), 1e-12), 1.0, 1e7)
    ps_, fields = [], []
    for O in others:
        O = np.asarray(O); So = scores(R.codes(O), R.dense(O)); inter = np.concatenate([_etav(*design(O[s:s + 100000])[:2], b2) for s in range(0, len(O), 100000)]); ps_.append(1 / (1 + np.exp(-(So.sum(1) + base + inter)))); fields.append(np.hstack([So, inter[:, None]]))
    names = list(uniq); o = np.argsort(-ed2); text = " ".join(f"{names[i].replace(' ', '_')}:{ed2[i]:.1f}" for i in o[:60]); print("  stage 2", text, flush=True)
    return ps_, dict(fields=fields, columns=p, edf_main=round(float(edf.sum()), 1), pairs=len(found), columns2=p2, edf2=round(float(ed2.sum()), 1), last_step=round(float(np.abs(d).max()), 5), found=" ".join(f"{i}x{j}:{q:.0f}" for q, i, j in found[:12])[:78], **{f"t{k}": text[k * 78:(k + 1) * 78] for k in range(7)})
