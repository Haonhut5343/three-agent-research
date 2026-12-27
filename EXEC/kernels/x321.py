"""Shared harness for one model family. tools/build_kernel.py joins it with EXEC/models/<name>.py into one Kaggle script.

The model file defines NAME and fit_predict(Xi, yi, Xv, yv, others, num, cat, seed) -> (list of probabilities, info).
REF = X-01 blend (OOF 0.836531): rank mean of lgb_raw, lgb_te, lgb_res.
PRIMARY test, the same for every family: AUC(0.75 REF + 0.25 R(model)) - AUC(REF). A new fourth member with equal share.
Without the X-01 kernel output attached, only the standalone AUC is reported. No submission.
"""
import argparse, glob, hashlib, json, os, shutil, subprocess, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

warnings.filterwarnings("ignore", message=".*iprint.*")
DIGEST = "6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67"  # reported by A-003
CODE = "b39cc0343c45"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
BAGS = 1  # build_kernel.py sets 5 for bagged kernels: 5 inner splits per outer fold, probabilities averaged
FOLDS = ""  # build_kernel.py x71#0+1 sets this: folds to train in this run, see --folds
HALVES = 1  # build_kernel.py sets 2 for "f10" kernels: each outer fold is scored in two halves, each by models that also train on the other half
REFS = ["blend", "lgb_raw", "lgb_te", "lgb_res"]


def rank01(s):
    return rankdata(s) / len(s)


def split_digest(ids, fold, y):
    o = np.argsort(ids, kind="stable")
    rows = "".join(f"{i},{f},{t}\n" for i, f, t in zip(ids[o].tolist(), fold[o].tolist(), y[o].tolist()))
    return hashlib.sha256(rows.encode()).hexdigest()


def placements(y, s):
    """DeLong components: P(score beats a random opposite-class row), ties count half."""
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    r = rankdata(np.r_[pos, neg])
    return (r[:m] - rankdata(pos)) / n, 1 - (r[m:] - rankdata(neg)) / m


def auc(y, s):
    return float(placements(y, s)[0].mean())


def compare(y, fold, a, b):
    """Paired AUC(a) - AUC(b) with a DeLong 95% interval and the fixed decision rule.

    The interval covers row sampling only, not training variance. mean_fold_delta ignores
    score offsets between folds; distrust a PASS when it disagrees with delta.
    """
    pa, na = placements(y, a)
    pb, nb = placements(y, b)
    d = float(pa.mean() - pb.mean())
    se = float(np.sqrt(np.var(pa - pb, ddof=1) / len(pa) + np.var(na - nb, ddof=1) / len(na)))
    folds = [auc(y[fold == f], a[fold == f]) - auc(y[fold == f], b[fold == f]) for f in range(5)]
    lo, hi = d - 1.96 * se, d + 1.96 * se
    up = sum(x > 0 for x in folds)
    verdict = "PASS" if d >= 1e-4 and lo > 0 and up >= 4 else "REJECT" if hi < 1e-4 else "INCONCLUSIVE"
    return dict(delta=d, mean_fold_delta=float(np.mean(folds)), lower95=lo, upper95=hi, fold_deltas=folds, folds_up=up, verdict=verdict)


def encode(train, test):
    """Label-free integer codes. Real columns keep their exact values."""
    feats = [c for c in train.columns if c not in ("id", "attrition")]
    X, Xt, num, cat = np.empty((len(train), len(feats))), np.empty((len(test), len(feats))), [], []
    for j, c in enumerate(feats):
        if pd.api.types.is_numeric_dtype(train[c]) and not pd.api.types.is_bool_dtype(train[c]):
            X[:, j], Xt[:, j] = train[c], test[c]
            num.append(j)
        else:
            lv = {v: k for k, v in enumerate(sorted(train[c].astype(str).unique()))}
            X[:, j] = train[c].astype(str).map(lv)
            Xt[:, j] = test[c].astype(str).map(lv).fillna(-1)
            cat.append(j)
    assert np.isfinite(X).all() and np.isfinite(Xt).all(), "missing values are not expected"
    return X, Xt, num, cat


def load_ref(folder, ids, fold, y):
    """Private X-01 OOF, accepted only when ids, folds and labels match this run."""
    if folder is None:
        folder = os.path.dirname(glob.glob("/kaggle/input/**/x01_oof_blend.csv", recursive=True)[0])
    out = {}
    for k in REFS:
        d = pd.read_csv(f"{folder}/x01_oof_{k}.csv").set_index("id").loc[ids]
        assert len(d) == len(ids) and (d.fold.to_numpy() == fold).all() and (d.y.to_numpy() == y).all(), k
        out[k] = d.p_yes.to_numpy()
    return out


def load_teacher(folder, f, n, digest):
    """Fold-strict soft labels for the test rows: mean test prediction of bagged models that never saw fold f."""
    ps = []
    for name in TEACHER:
        hits = sorted(glob.glob(f"{folder}/**/{name}_s*_fold{f}_bag*.npz", recursive=True))
        assert len(hits) == 5, f"teacher {name}, fold {f}: expected 5 files, found {len(hits)}"
        for h in hits:
            z = np.load(h)
            assert str(z["key"]).startswith(digest) and len(z["pte"]) == n, h
            ps.append(z["pte"])
    return np.mean(ps, 0)


def add_fields(folder, X, Xt, digest):
    """Second level: appends the OOF per-column evidence of FIELDS_FROM as extra columns behind the raw ones. num and cat do not list them."""
    for name in FIELDS_FROM:
        hits = sorted(glob.glob(f"{folder}/**/{name}_fields.npz", recursive=True))
        assert len(hits) == 1, f"{len(hits)} files {name}_fields.npz, expected one"
        z = np.load(hits[0]); assert str(z["digest"]) == digest and len(z["oof"]) == len(X) and len(z["test"]) == len(Xt), hits[0]
        # test evidence is a mean over fold networks: a spread clearly below 1 means it is smoother than what the second level learned on
        a, b = z["oof"].sum(1, dtype=float), z["test"].sum(1, dtype=float); ratio = z["test"].std(0) / (z["oof"].std(0) + 1e-9)
        print("FIELDS_CHECK=" + json.dumps(dict(name=name, logit_sd_oof=round(float(a.std()), 4), logit_sd_test=round(float(b.std()), 4), logit_mean_shift=round(float(b.mean() - a.mean()), 4),
                                                column_sd_ratio_min_median=[round(float(q), 4) for q in (ratio.min(), np.median(ratio))])), flush=True)
        X, Xt = np.hstack([X, z["oof"]]), np.hstack([Xt, z["test"]])
    return X, Xt


def run(X, y, Xt, num, cat, fold, seed, out, digest, fold_list=range(5), teacher=None):
    """Saves every finished fold, so a restarted kernel in the same folder resumes."""
    oof, test, info = np.full(len(y), np.nan), np.zeros(len(Xt)), []
    Fo = Ft = None  # per-column evidence of generative models, saved for a second level
    for f, h in [(f, h) for f in fold_list for h in range(HALVES)]:
        va = np.flatnonzero(fold == f)
        if HALVES > 1:  # 90 percent of the rows for training instead of 80, the official folds stay the reporting unit
            va = va[np.array_split(np.random.RandomState(7000 + f).permutation(len(va)), HALVES)[h]]
            va.sort()
        tr = np.setdiff1d(np.arange(len(y)), va)
        tag, sf = f"fold{f}" + (f"h{h}" if HALVES > 1 else ""), f + 10 * h
        kw = {} if teacher is None else dict(soft=(Xt.copy(), load_teacher(teacher, f, len(Xt), digest)))
        rows, pvas, ptes, fv, ft = [], [], [], [], []
        for b in range(BAGS):
            i, v = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=2000 + sf + 100 * b).split(tr, y[tr]))
            i, v = tr[i], tr[v]
            path, key = f"{out}/{NAME}_s{seed}_{tag}_bag{b}.npz", f"{digest}-{CODE}-{seed}-{len(Xt)}"
            if os.path.exists(path) and str(np.load(path)["key"]) == key:
                z = np.load(path)
                p1, p2, row, fields = z["pva"], z["pte"], json.loads(str(z["row"])), [z["fva"], z["fte"]] if "fva" in z else None
            else:
                t0 = time.time()
                (p1, p2), extra = fit_predict(X[i].copy(), y[i].copy(), X[v].copy(), y[v].copy(), [X[va].copy(), Xt.copy()], list(num), list(cat), seed + sf + 100 * b, **kw)
                fields = extra.pop("fields", None)  # [rows x columns] for va and test, their row sum plus a constant is the logit
                assert len(p1) == len(va) and len(p2) == len(Xt) and np.isfinite(p1).all() and np.isfinite(p2).all()
                row = dict(auc=round(auc(y[va], p1), 6), sec=round(time.time() - t0, 1),
                           info={k: (u if isinstance(u, (int, float, str)) else str(u)[:80]) for k, u in extra.items()})
                np.savez_compressed(path, pva=p1, pte=p2, row=json.dumps(row), key=key, **({} if fields is None else dict(fva=fields[0].astype(np.float32), fte=fields[1].astype(np.float32))))
            print(json.dumps(dict(fold=int(f), bag=b, **row)), flush=True)
            rows.append(row); pvas.append(p1); ptes.append(p2)
            if fields is not None:
                fv.append(fields[0]); ft.append(fields[1])
        pva, pte = np.mean(pvas, 0), np.mean(ptes, 0)
        row = dict(fold=int(f), **rows[0]) if BAGS == 1 else dict(fold=int(f), auc=round(auc(y[va], pva), 6), bag_auc=[q["auc"] for q in rows],
                   sec=round(sum(q["sec"] for q in rows), 1), info=[q["info"] for q in rows])
        oof[va] = pva
        if fv:
            if Fo is None:
                Fo, Ft = np.zeros((len(y), fv[0].shape[1]), np.float32), np.zeros((len(Xt), fv[0].shape[1]), np.float32)
            Fo[va] = np.mean(fv, 0)
            Ft += np.mean(ft, 0).astype(np.float32) / len(fold_list) / HALVES
        test += pte / len(fold_list) / HALVES
        info.append(row)
    if Fo is not None and len(list(fold_list)) == 5:
        np.savez(f"{out}/{NAME}_fields.npz", oof=Fo, test=Ft, digest=digest)
    return oof, test, info


def summarize(y, fold, p, old):
    res = dict(oof_auc={NAME: auc(y, p)})
    if old:
        ref = old["blend"]
        res["oof_auc"].update({"x01_" + k: auc(y, v) for k, v in old.items()})
        s = 0.75 * ref + 0.25 * rank01(p)
        res["oof_auc"]["ref_plus_model"] = auc(y, s)
        res["comparisons"] = {"ref_plus_model-ref": compare(y, fold, s, ref), f"{NAME}-lgb_te": compare(y, fold, p, old["lgb_te"])}
        res["spearman_with_ref"] = float(np.corrcoef(rank01(p), rank01(ref))[0, 1])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--ref", help="folder with x01_oof_*.csv"); ap.add_argument("--out", default=".")
    ap.add_argument("--teacher", default="/kaggle/input", help="folder searched for teacher npz files")
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--any-data", action="store_true", help="tests only: skip the official split check")
    ap.add_argument("--folds", default=FOLDS, help="'0,1' trains these folds only and stops, '0+1' starts one process per card, 'merge' takes finished folds from the inputs")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    if "+" in a.folds:
        same = ["--out", a.out, "--seed", str(a.seed)] + (["--data", a.data] if a.data else []) + (["--ref", a.ref] if a.ref else []) + (["--any-data"] if a.any_data else [])
        ps = [subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), *same, "--folds", part], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}) for g, part in enumerate(a.folds.split("+"))]
        codes = [p.wait() for p in ps]
        print("PARTS", a.folds, "exit codes", codes, flush=True)
        assert not any(codes), "a part failed"
        return
    if a.folds == "merge":
        for p in glob.glob(f"/kaggle/input/**/{NAME}_s{a.seed}_fold*_bag*.npz", recursive=True):
            shutil.copy(p, a.out)
        got = glob.glob(f"{a.out}/{NAME}_s{a.seed}_fold*_bag*.npz")
        assert len(got) == 5 * BAGS * HALVES, f"{len(got)} finished folds found"
    if a.data is None:
        hits = glob.glob("/kaggle/input/**/playground-series-s6e12/train.csv", recursive=True)
        assert len(hits) == 1, "Add the competition playground-series-s6e12 as notebook input"
        a.data = os.path.dirname(hits[0])
    train, test = pd.read_csv(f"{a.data}/train.csv"), pd.read_csv(f"{a.data}/test.csv")
    assert set(train.attrition) == {"Yes", "No"}
    y, ids = (train.attrition == "Yes").to_numpy(int), train.id.to_numpy()
    fold = np.empty(len(y), int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        fold[va] = f
    digest = split_digest(ids, fold, y)
    assert a.any_data or digest == DIGEST, f"split differs from the A-series: {digest}"
    old = {}
    if a.ref or glob.glob("/kaggle/input/**/x01_oof_blend.csv", recursive=True):
        old = load_ref(a.ref, ids, fold, y)
    X, Xt, num, cat = encode(train, test)
    if "FIELDS_FROM" in globals() and not a.any_data:
        X, Xt = add_fields("/kaggle/input", X, Xt, digest)
    if a.folds and a.folds != "merge":
        run(X, y, Xt, num, cat, fold, a.seed, a.out, digest, [int(f) for f in a.folds.split(",")])
        print("FOLDS DONE", a.folds, round((time.time() - t0) / 60, 1), "minutes", flush=True)
        return
    p, pt, info = run(X, y, Xt, num, cat, fold, a.seed, a.out, digest, teacher=a.teacher if "TEACHER" in globals() else None)
    res = dict(experiment=NAME, seed=a.seed, split_digest=digest, **summarize(y, fold, p, old), folds=info, submitted=False,
               minutes=round((time.time() - t0) / 60, 1))
    pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=p)).to_csv(f"{a.out}/{NAME}_oof.csv", index=False)
    pd.DataFrame(dict(id=test.id, attrition=pt)).to_csv(f"{a.out}/{NAME}_test.csv", index=False)
    with open(f"{a.out}/{NAME}_result.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("MODEL_RESULT=" + json.dumps(res), flush=True)


# ---- model x321 ----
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


if __name__ == "__main__":
    main()
