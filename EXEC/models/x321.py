"""X-321: additive logit on many resolutions of every number, every resolution with its own ridge penalty, all penalties learned inside the training rows.

X-320: a plain ridge logit on the split tokens of X-63 is already as good as good trees, and exact incomes add more. The data are close to
additive, so what is left is estimation noise. Every column gets several one-hot blocks (exact value, whole part, decimal digit, coarser and shifted
bins). penalty = 0.5 * sum over blocks of lambda_g * |w_g|^2. The log lambdas are tuned by the logloss of an inner 4-fold split; the gradient for all
of them together costs one linear solve (implicit differentiation): dV/dlog lambda_g = -lambda_g * w_g . (H^-1 grad V)_g.
The final fit uses all training rows. No early stopping, no random part except the inner split.
"""
import numba as nb
from scipy.optimize import minimize

NAME = "x321_additive_blocks"
PIP = []
INNER, STEPS, START = 4, 40, 50.0
if os.environ.get("GENTF_FAST") == "1":
    INNER, STEPS = 2, 6


def _blocks(v, kind, edges):
    """Integer keys, one array per resolution. v: tenths for decimals, plain values otherwise."""
    if kind == "cat":
        return [v]
    if kind == "dec":
        return [v, v // 10, v % 10, v // 5, v // 20, v // 50, (v + 5) // 10, (v + 10) // 20, np.where(v % 10 == 0, v // 10, -1), np.searchsorted(edges, v)]
    if kind == "long":
        ten = 10 ** np.maximum(np.floor(np.log10(np.maximum(v, 1))).astype(np.int64) - 2, 0)
        return [v, v // ten + 10000 * ten, v % ten + 10000 * ten, v // (10 * ten) + 10000 * ten, v // 20, v // 50, v // 100, v // 250, v // 500, v // 1000, (v + 500) // 1000, v % 100, v % 10, v % 1000 // 10, np.searchsorted(edges, v)]
    return [v, v // 2, v // 5, v // 10, (v + 5) // 10, v % 10, v % 5, np.searchsorted(edges, v)]


class Design:
    """Codes of all blocks, columns of equal partition are dropped. A key that was not seen in training has code -1 and adds nothing."""

    def fit(self, X, num):
        self.kind, self.edges, self.maps, self.field, self.what = [], [], [], [], []
        for j in range(X.shape[1]):
            x = X[:, j]; dec = j in num and bool(np.any(np.abs(x - np.round(x)) > 1e-6))
            self.kind.append("cat" if j not in num else "dec" if dec else "long" if len(np.unique(x)) > 1000 else "int")
            v = self.whole(x, self.kind[-1]); self.edges.append(np.unique(np.quantile(v, np.arange(1, 20) / 20))); seen = set()
            for q, p in enumerate(_blocks(v, self.kind[-1], self.edges[-1])):
                u, i, n = np.unique(p, return_inverse=True, return_counts=True)
                first = np.full(len(u), len(p)); np.minimum.at(first, i, np.arange(len(p))); key = hash(first[i].tobytes())  # the partition, not the names
                if len(u) > 1 and key not in seen:
                    seen.add(key); self.maps.append(u); self.field.append(j); self.what.append(q)
        self.off = np.r_[0, np.cumsum([len(u) for u in self.maps])].astype(np.int64)
        return self

    @staticmethod
    def whole(x, kind):
        return np.round(x * (10 if kind == "dec" else 1)).astype(np.int64)

    def transform(self, X):
        """blocks x rows, global level numbers, last level + 1 = unseen."""
        out, g = np.empty((len(self.maps), len(X)), np.int32), 0
        for j in range(X.shape[1]):
            B = _blocks(self.whole(X[:, j], self.kind[j]), self.kind[j], self.edges[j])
            while g < len(self.maps) and self.field[g] == j:
                u, p = self.maps[g], B[self.what[g]]; i = np.clip(np.searchsorted(u, p), 0, len(u) - 1)
                out[g] = np.where(u[i] == p, self.off[g] + i, self.off[-1]); g += 1
        return out


@nb.njit(parallel=True, fastmath=True, cache=False)
def _mul(C, w, out):
    """out = design @ w, rows in chunks that stay in the cache. The last entry of w is the unseen level and stays 0."""
    n, m = C.shape[1], 8192
    for c in nb.prange((n + m - 1) // m):
        a, b = c * m, min(n, (c + 1) * m)
        for i in range(a, b):
            out[i] = 0.0
        for g in range(C.shape[0]):
            for i in range(a, b):
                out[i] += w[C[g, i]]


@nb.njit(parallel=True, fastmath=True, cache=False)
def _tmul(C, r, out):
    """out = design.T @ r. Blocks own separate levels, so they run side by side; the unseen level is cleared by the caller."""
    last = len(out) - 1
    for g in nb.prange(C.shape[0]):
        lo = 2 ** 60; hi = -1
        for i in range(C.shape[1]):
            k = C[g, i]
            if k != last:
                lo = min(lo, k); hi = max(hi, k)
        if hi >= 0:
            t = np.zeros(hi - lo + 1)
            for i in range(C.shape[1]):
                k = C[g, i]
                if k != last:
                    t[k - lo] += r[i]
            for k in range(lo, hi + 1):
                out[k] = t[k - lo]


class Fit:
    """Penalised logistic regression by Newton steps with conjugate gradients. State is kept, so nearby penalties start warm."""

    def __init__(self, C, y, levels):
        self.C, self.y, self.D = C, y.astype(np.float64), levels
        self.w, self.b, self.eta = np.zeros(levels + 1), float(np.log(y.mean() / (1 - y.mean()))), None
        self.last = None

    def mul(self, w):
        out = np.empty(self.C.shape[1]); _mul(self.C, w, out); return out

    def tmul(self, r):
        out = np.zeros(self.D + 1); _tmul(self.C, r, out); out[-1] = 0; return out

    def solve(self, h, lam, r, r0, tol, most=150):
        """H x = r for the weights and the intercept."""
        diag = self.tmul(h) + lam; diag[-1] = 1; d0 = h.sum(); x, x0 = np.zeros_like(r), 0.0
        z, z0 = r / diag, r0 / d0; p, p0 = z.copy(), z0; rz = r @ z + r0 * z0; stop = tol ** 2 * rz
        for _ in range(most):
            q = h * (self.mul(p) + p0); Ap, A0 = self.tmul(q) + lam * p, q.sum(); Ap[-1] = 0
            a = rz / (p @ Ap + p0 * A0); x += a * p; x0 += a * p0; r = r - a * Ap; r0 = r0 - a * A0
            z, z0 = r / diag, r0 / d0; new = r @ z + r0 * z0
            if new <= stop:
                break
            p, p0, rz = z + new / rz * p, z0 + new / rz * p0, new
        return x, x0

    def loss(self, eta, w, lam):
        return float(np.logaddexp(0, eta).sum() - self.y @ eta + 0.5 * (lam * w * w).sum())

    def fit(self, lam, tol=1e-7, most=30):
        eta = self.mul(self.w) + self.b; f = self.loss(eta, self.w, lam)
        for _ in range(most):
            p = _sig(eta); h = np.maximum(p * (1 - p), 1e-6); r = self.tmul(self.y - p) - lam * self.w; r[-1] = 0
            dx, d0 = self.solve(h, lam, r, float((self.y - p).sum()), 1e-3); step = 1.0; de = self.mul(dx) + d0
            while True:
                w, e = self.w + step * dx, eta + step * de; new = self.loss(e, w, lam)
                if new <= f + 1e-9 * abs(f) or step < 1e-3:
                    break
                step /= 2
            self.w, self.b, eta, gain, f = w, self.b + step * d0, e, f - new, new
            if gain < tol * abs(f) * 1e-1:
                break
        self.eta, p = eta, _sig(eta); self.h = np.maximum(p * (1 - p), 1e-6)
        return self


def _sig(z):
    return 0.5 * (1 + np.tanh(0.5 * z))


def _tune(C, y, off, seed):
    """Log penalties of all blocks, by the logloss of the inner folds."""
    D = int(off[-1]); part = np.empty(len(y), int); G = len(off) - 1
    for f, (_, v) in enumerate(StratifiedKFold(INNER, shuffle=True, random_state=int(seed)).split(y, y)):
        part[v] = f
    sets = [(Fit(C[:, part != f], y[part != f], D), np.ascontiguousarray(C[:, part == f]), y[part == f]) for f in range(INNER)]
    block = np.repeat(np.arange(G), np.diff(off)); log, t0 = [], time.time()

    def f(th):
        lam = np.r_[np.exp(th)[block], 0.0]; V, g = 0.0, np.zeros(G)
        for m, Cv, yv in sets:
            m.fit(lam); e = np.empty(len(yv)); _mul(Cv, m.w, e); e += m.b
            V += float(np.logaddexp(0, e).sum() - yv @ e); r = _sig(e) - yv; gv = np.zeros(D + 1); _tmul(Cv, r, gv); gv[-1] = 0
            u, _ = m.solve(m.h, lam, gv, float(r.sum()), 1e-3)
            g -= np.bincount(block, (lam * m.w * u)[:-1], minlength=G)
        log.append(V / len(y))
        if len(log) in (1, 2, 5) or len(log) % 10 == 0:
            print(f"  step {len(log)} inner logloss {V / len(y):.7f} {time.time() - t0:.0f} s", flush=True)
        return V, g  # sum over rows, so the stopping rule of L-BFGS sees useful sizes

    s = minimize(f, np.full(G, np.log(START)), jac=True, method="L-BFGS-B", bounds=[(np.log(0.5), np.log(3e5))] * G, options=dict(maxfun=STEPS, maxiter=STEPS, maxcor=20))
    return s.x, log


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    X, y = np.vstack([Xi, Xv]), np.concatenate([np.asarray(yi).ravel(), np.asarray(yv).ravel()]).astype(np.int64)
    d = Design().fit(X, set(num)); C = d.transform(X); D = int(d.off[-1])
    th, log = _tune(C, y, d.off, seed); block = np.repeat(np.arange(len(th)), np.diff(d.off))
    m = Fit(C, y, D).fit(np.r_[np.exp(th)[block], 0.0], tol=1e-8)
    names = [f"{d.field[g]}.{d.what[g]}:{np.exp(th[g]):.0f}:{np.std(m.w[C[g]]):.3f}" for g in range(len(th))]
    print("BLOCKS column.resolution:penalty:spread " + " ".join(names), flush=True)
    fields, out = [], []
    for Z in others:
        c = d.transform(np.asarray(Z)); F = np.zeros((c.shape[1], X.shape[1]), np.float32)
        for g, j in enumerate(d.field):
            F[:, j] += m.w[c[g]]
        fields.append(F); out.append(_sig(F.sum(1, dtype=np.float64) + m.b))
    return out, dict(fields=fields, blocks=len(th), levels=D, steps=len(log), inner_first=log[0], inner_best=min(log), rows=len(X))
