"""Shared harness for one model family. tools/build_kernel.py joins it with EXEC/models/<name>.py into one Kaggle script.

The model file defines NAME and fit_predict(Xi, yi, Xv, yv, others, num, cat, seed) -> (list of probabilities, info).
REF = X-01 blend (OOF 0.836531): rank mean of lgb_raw, lgb_te, lgb_res.
PRIMARY test, the same for every family: AUC(0.75 REF + 0.25 R(model)) - AUC(REF). A new fourth member with equal share.
Without the X-01 kernel output attached, only the standalone AUC is reported. No submission.
"""
import argparse, glob, hashlib, json, os, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

warnings.filterwarnings("ignore", message=".*iprint.*")
DIGEST = "6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67"  # reported by A-003
CODE = "ffe534b7a729"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
BAGS = 1  # build_kernel.py sets 5 for bagged kernels: 5 inner splits per outer fold, probabilities averaged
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
    if Fo is not None:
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
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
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
    p, pt, info = run(X, y, Xt, num, cat, fold, a.seed, a.out, digest, teacher=a.teacher if "TEACHER" in globals() else None)
    res = dict(experiment=NAME, seed=a.seed, split_digest=digest, **summarize(y, fold, p, old), folds=info, submitted=False,
               minutes=round((time.time() - t0) / 60, 1))
    pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=p)).to_csv(f"{a.out}/{NAME}_oof.csv", index=False)
    pd.DataFrame(dict(id=test.id, attrition=pt)).to_csv(f"{a.out}/{NAME}_test.csv", index=False)
    with open(f"{a.out}/{NAME}_result.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("MODEL_RESULT=" + json.dumps(res), flush=True)


# ---- model x53 ----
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


if __name__ == "__main__":
    main()
