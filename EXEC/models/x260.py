"""X-260: Bayesian additive logit on many readings of every column, with its own prior variance for every reading, plus products of the column scores.

Lane C measured that a plain ridge logit on the split tokens is already close to the generative models. Here every column enters in several readings at once: linear,
ten groups, whole number, decimal digit, exact value, and for income leading digits, rest and last digits. Reading b has effects ~ N(0, 1 / lam_b). All lam_b are learned
from the training rows alone by the evidence fixed point lam_b = (K_b - lam_b trace(H^-1)_bb) / |beta_b|^2 (MacKay, Schall), so a reading without signal vanishes.
Stage 2: the additive logit is the offset, products of two column scores and of two standardised numbers get two more variances. No holdout, no tuning on scored rows.
"""
import numba as nb
from scipy.linalg import cho_factor, cho_solve, lapack

NAME = "x260_bayes_additive"
PIP = []
ROUNDS = 5 if os.environ.get("GENTF_FAST") == "1" else 20


@nb.njit(parallel=True, fastmath=True)
def _gram(C, Z, w, p, q, threads):
    """X'WX for one-hot codes C (columns already shifted) and a few dense columns Z behind them. Upper part of the one-hot block only."""
    n, k = C.shape; acc = np.zeros((threads, p + q, p + q), np.float32); step = (n + threads - 1) // threads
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
    c = cho_factor(H, lower=False, overwrite_a=True, check_finite=False); d = cho_solve(c, g, check_finite=False); inv, _ = lapack.dpotri(c[0], lower=0, overwrite_c=True); return d, np.diag(inv).copy()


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
    beta, lam, edf, last = _fit(C, Z, y, group, np.full(nb_ + 1, 100.0), 1e-6, ROUNDS)

    def scores(C, Z):  # one score per column
        S = np.zeros((len(C), R.k), np.float64)
        for b, j in enumerate(R.owner):
            S[:, j] += beta[C[:, b]]
        for a, j in enumerate(num):
            S[:, j] += beta[p + a] * Z[:, a]
        return S

    S = scores(C, Z); mu, base = S.mean(0), beta[-1]; ia, ib = np.triu_indices(R.k); za, zb = np.triu_indices(len(num))

    def pairs(S, Z):
        return np.hstack([(S - mu)[:, ia] * (S - mu)[:, ib], (Z[:, za] * Z[:, zb]) * 0.1]).astype(np.float32)

    P = pairs(S, Z); pm, ps = P.mean(0), P.std(0) + 1e-9; P = (P - pm) / ps; P = np.hstack([P, np.ones((len(P), 1), np.float32)]).astype(np.float32); e = S.sum(1) + base
    n, k = len(P), P.shape[1]; g2 = np.r_[np.zeros(len(ia)), np.ones(len(za)), -1].astype(int); lam2, b2 = np.array([1e4, 1e4]), np.zeros(k); K2 = np.array([len(ia), len(za)], float)
    for it in range(8):
        H, g = np.zeros((k, k)), np.zeros(k)
        for s in range(0, n, 50000):
            x = P[s:s + 50000]; m = 1 / (1 + np.exp(-np.clip(e[s:s + 50000] + x @ b2.astype(np.float32), -30, 30))); g += x.T @ (y[s:s + 50000] - m).astype(np.float32); xw = x * np.sqrt(m * (1 - m)).astype(np.float32)[:, None]; H += xw.T @ xw
        pen = np.where(g2 >= 0, lam2[np.maximum(g2, 0)], 1e-6); H[np.arange(k), np.arange(k)] += pen; d, dv = _solve(H, g - pen * b2); b2 = b2 + d
        if it < 6:
            t = g2 >= 0; ed2 = np.maximum(K2 - lam2 * np.bincount(g2[t], dv[t]), 1e-3); lam2 = np.clip(ed2 / np.maximum(np.bincount(g2[t], b2[t] ** 2), 1e-12), 1.0, 1e9)
    ps_, fields, add = [], [], []
    for O in others:
        Co, Zo = R.codes(np.asarray(O)), R.dense(np.asarray(O)); So = scores(Co, Zo); inter = np.concatenate([((pairs(So[s:s + 50000], Zo[s:s + 50000]) - pm) / ps) @ b2[:-1].astype(np.float32) for s in range(0, len(So), 50000)]) + b2[-1]
        ps_.append(1 / (1 + np.exp(-(So.sum(1) + base + inter)))); fields.append(np.hstack([So, inter[:, None]])); add.append(So.sum(1))
    top = np.argsort(-edf)[:10]; names = R.names + ["linear"]; print("  readings", {names[i]: [int(lam[i]), round(float(edf[i]), 1)] for i in np.argsort(-edf)}, "pairs", lam2.round().tolist(), ed2.round(1).tolist(), flush=True)
    return ps_, dict(fields=fields, columns=p, edf_total=round(float(edf.sum()), 1), last_step=round(last, 5), pair_edf=str(ed2.round(1).tolist()), pair_lam=str(lam2.round().tolist()), top=str([names[i] for i in top])[:78])
