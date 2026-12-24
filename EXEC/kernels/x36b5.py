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
CODE = "a85e546c6011"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
BAGS = 5  # build_kernel.py sets 5 for bagged kernels: 5 inner splits per outer fold, probabilities averaged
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


def run(X, y, Xt, num, cat, fold, seed, out, digest, fold_list=range(5), teacher=None):
    """Saves every finished fold, so a restarted kernel in the same folder resumes."""
    oof, test, info = np.full(len(y), np.nan), np.zeros(len(Xt)), []
    for f, h in [(f, h) for f in fold_list for h in range(HALVES)]:
        va = np.flatnonzero(fold == f)
        if HALVES > 1:  # 90 percent of the rows for training instead of 80, the official folds stay the reporting unit
            va = va[np.array_split(np.random.RandomState(7000 + f).permutation(len(va)), HALVES)[h]]
            va.sort()
        tr = np.setdiff1d(np.arange(len(y)), va)
        tag, sf = f"fold{f}" + (f"h{h}" if HALVES > 1 else ""), f + 10 * h
        kw = {} if teacher is None else dict(soft=(Xt.copy(), load_teacher(teacher, f, len(Xt), digest)))
        rows, pvas, ptes = [], [], []
        for b in range(BAGS):
            i, v = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=2000 + sf + 100 * b).split(tr, y[tr]))
            i, v = tr[i], tr[v]
            path, key = f"{out}/{NAME}_s{seed}_{tag}_bag{b}.npz", f"{digest}-{CODE}-{seed}-{len(Xt)}"
            if os.path.exists(path) and str(np.load(path)["key"]) == key:
                z = np.load(path)
                p1, p2, row = z["pva"], z["pte"], json.loads(str(z["row"]))
            else:
                t0 = time.time()
                (p1, p2), extra = fit_predict(X[i].copy(), y[i].copy(), X[v].copy(), y[v].copy(), [X[va].copy(), Xt.copy()], list(num), list(cat), seed + sf + 100 * b, **kw)
                assert len(p1) == len(va) and len(p2) == len(Xt) and np.isfinite(p1).all() and np.isfinite(p2).all()
                row = dict(auc=round(auc(y[va], p1), 6), sec=round(time.time() - t0, 1),
                           info={k: (u if isinstance(u, (int, float, str)) else str(u)[:80]) for k, u in extra.items()})
                np.savez_compressed(path, pva=p1, pte=p2, row=json.dumps(row), key=key)
            print(json.dumps(dict(fold=int(f), bag=b, **row)), flush=True)
            rows.append(row); pvas.append(p1); ptes.append(p2)
        pva, pte = np.mean(pvas, 0), np.mean(ptes, 0)
        row = dict(fold=int(f), **rows[0]) if BAGS == 1 else dict(fold=int(f), auc=round(auc(y[va], pva), 6), bag_auc=[q["auc"] for q in rows],
                   sec=round(sum(q["sec"] for q in rows), 1), info=[q["info"] for q in rows])
        oof[va] = pva
        test += pte / len(fold_list) / HALVES
        info.append(row)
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
    p, pt, info = run(X, y, Xt, num, cat, fold, a.seed, a.out, digest, teacher=a.teacher if "TEACHER" in globals() else None)
    res = dict(experiment=NAME, seed=a.seed, split_digest=digest, **summarize(y, fold, p, old), folds=info, submitted=False,
               minutes=round((time.time() - t0) / 60, 1))
    pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=p)).to_csv(f"{a.out}/{NAME}_oof.csv", index=False)
    pd.DataFrame(dict(id=test.id, attrition=pt)).to_csv(f"{a.out}/{NAME}_test.csv", index=False)
    with open(f"{a.out}/{NAME}_result.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("MODEL_RESULT=" + json.dumps(res), flush=True)


# ---- model x36 ----
"""X-36: averaged one-dependence estimators followed by a LightGBM correction.

Draft by D4 (round 118), reviewed by Claude, logic unchanged.
"""
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

NAME = "x36_aode_glmstart"
PIP = []
TRANSDUCTIVE = True

_X36_M_TE = 20.0
_X36_M_ODE = 20.0
_X36_ALPHA_ODE = 0.5
_X36_PAIRS = [(15, 17), (13, 17), (4, 15), (10, 16)]


def _x36_sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _x36_te_fit(x, y, m):
    v, inv = np.unique(x, return_inverse=True)
    n, s, pr = np.bincount(inv), np.bincount(inv, weights=y), y.mean()
    p = (s + m * pr) / (n + m)
    lo, base = np.log(p / (1.0 - p)), np.log(pr / (1.0 - pr))

    def f(z):
        i = np.minimum(np.searchsorted(v, z), len(v) - 1)
        return np.where(v[i] == z, lo[i], base)

    return f


def _x36_keys(X, num, ref):
    K = [X[:, j] for j in range(X.shape[1])]
    for j in num:
        t = np.round(X[:, j] * 10.0).astype(np.int64)
        if ref["decimal"][j]:
            K += [t // 10, t % 10]
    q = np.round(X[:, ref["income"]]).astype(np.int64)
    lead_pow = np.maximum(
        np.floor(np.log10(np.maximum(q, 1))).astype(np.int64) - 2, 0
    )
    K += [
        q // 100 % 10,
        q % 100,
        q // (10 ** lead_pow),
    ]
    for a, b in ref["pairs"]:
        K.append(
            ref["bin"](a, X[:, a]).astype(np.int64) * 1000
            + ref["bin"](b, X[:, b]).astype(np.int64)
        )
    return np.stack([k.astype(np.float64) for k in K], axis=1)


def _x36_make_T(A, Xi, yi, num, cat, seed, nlev):
    ref = dict(
        decimal={
            j: bool(np.any(np.abs(Xi[:, j] - np.round(Xi[:, j])) > 1e-6))
            for j in num
        },
        income=max(nlev, key=nlev.get),
        pairs=_X36_PAIRS,
        bin=lambda j, z: (
            np.searchsorted(
                ref_edges[j], z, side="right"
            )
            if nlev.get(j, 0) > 20
            else np.round(z).astype(np.int64) + 1
        ),
    )
    ref_edges = {
        j: np.unique(np.quantile(Xi[:, j], np.linspace(0.0, 1.0, 21)[1:-1]))
        for j in num
    }
    K = _x36_keys(A, num, ref)
    ni = len(Xi)
    T = np.empty(K.shape, dtype=np.float32)

    skf = StratifiedKFold(5, shuffle=True, random_state=seed + 4000)
    for a, b in skf.split(np.zeros(ni, dtype=np.int8), yi):
        for j in range(K.shape[1]):
            T[b, j] = _x36_te_fit(K[a, j], yi[a], _X36_M_TE)(K[b, j])
    for j in range(K.shape[1]):
        T[ni:, j] = _x36_te_fit(K[:ni, j], yi, _X36_M_TE)(K[ni:, j])
    return T


def _x36_map_exact(train_vals, all_vals):
    v = np.unique(train_vals)
    if len(v) == 0:
        return np.zeros(len(all_vals), dtype=np.int32), 1
    idx = np.searchsorted(v, all_vals)
    safe = np.minimum(idx, len(v) - 1)
    ok = (idx < len(v)) & (v[safe] == all_vals)
    code = np.where(ok, idx + 1, 0).astype(np.int32)
    return code, len(v) + 1


def _x36_ode_encodings(A, ni, num, nlev):
    ncol = A.shape[1]
    numset = set(num)
    income_idx = max(nlev, key=nlev.get)
    P, C, npar, nchild = [], [], [], []

    for p in range(ncol):
        if p in numset and nlev.get(p, 0) > 20:
            edges = np.unique(
                np.quantile(A[:ni, p], np.linspace(0.0, 1.0, 21)[1:-1])
            )
            code = np.searchsorted(edges, A[:, p], side="right").astype(np.int32)
            P.append(code)
            npar.append(len(edges) + 1)
        else:
            code, npv = _x36_map_exact(A[:ni, p], A[:, p])
            P.append(code)
            npar.append(npv)

    for j in range(ncol):
        if j == income_idx:
            vals = np.floor(A[:, j] / 100.0)
        else:
            vals = A[:, j]
        code, ncv = _x36_map_exact(vals[:ni], vals)
        C.append(code)
        nchild.append(ncv)

    return P, C, npar, nchild


def _x36_ode_fit_score(P, C, npar, nchild, fit_idx, score_idx, yi, S):
    ncol = len(P)
    fit_idx = np.asarray(fit_idx)
    score_idx = np.asarray(score_idx)
    yfit = (yi[fit_idx] > 0.5).astype(np.int8)
    n1 = int(yfit.sum())
    n0 = len(fit_idx) - n1

    Psub = [P[p][fit_idx] for p in range(ncol)]
    Csub = [C[j][fit_idx] for j in range(ncol)]
    Psc = [P[p][score_idx] for p in range(ncol)]
    Csc = [C[j][score_idx] for j in range(ncol)]

    par0, par1 = [None] * ncol, [None] * ncol
    ch0, ch1 = [None] * ncol, [None] * ncol

    for p in range(ncol):
        u = npar[p]
        bc = np.bincount(Psub[p] * 2 + yfit, minlength=2 * u)
        par0[p] = bc[0::2]
        par1[p] = bc[1::2]

    for j in range(ncol):
        v = nchild[j]
        bc = np.bincount(Csub[j] * 2 + yfit, minlength=2 * v)
        ch0[j] = bc[0::2]
        ch1[j] = bc[1::2]

    pm0 = [
        (ch0[j].astype(np.float64) + _X36_ALPHA_ODE)
        / (n0 + _X36_ALPHA_ODE * nchild[j])
        for j in range(ncol)
    ]
    pm1 = [
        (ch1[j].astype(np.float64) + _X36_ALPHA_ODE)
        / (n1 + _X36_ALPHA_ODE * nchild[j])
        for j in range(ncol)
    ]

    for p in range(ncol):
        u = npar[p]
        pp0 = (par0[p].astype(np.float64) + _X36_ALPHA_ODE) / (
            n0 + _X36_ALPHA_ODE * u
        )
        pp1 = (par1[p].astype(np.float64) + _X36_ALPHA_ODE) / (
            n1 + _X36_ALPHA_ODE * u
        )
        self_llr = np.log(pp1 / pp0)
        acc = self_llr[Psc[p]].astype(np.float32)

        denlog = np.log(
            (par0[p].astype(np.float64) + _X36_M_ODE)
            / (par1[p].astype(np.float64) + _X36_M_ODE)
        )

        for j in range(ncol):
            if j == p:
                continue
            v = nchild[j]
            sz = u * v
            idx = Psub[p] * v + Csub[j]
            bc = np.bincount(idx * 2 + yfit, minlength=2 * sz)
            c0 = bc[0::2].reshape(u, v)
            c1 = bc[1::2].reshape(u, v)

            num0 = c0 + _X36_M_ODE * pm0[j][None, :]
            num1 = c1 + _X36_M_ODE * pm1[j][None, :]
            llr = np.log(num1 / num0) + denlog[:, None]
            tab = llr.astype(np.float32).reshape(-1)
            acc += tab[Psc[p] * v + Csc[j]]

        S[p, score_idx] = acc


def _x36_ode_scores(A, yi, num, nlev, ni, seed):
    P, C, npar, nchild = _x36_ode_encodings(A, ni, num, nlev)
    ncol = A.shape[1]
    S = np.empty((ncol, len(A)), dtype=np.float32)

    skf = StratifiedKFold(5, shuffle=True, random_state=seed + 5000)
    for a, b in skf.split(np.zeros(ni, dtype=np.int8), yi):
        _x36_ode_fit_score(P, C, npar, nchild, a, b, yi, S)

    fit_all = np.arange(ni)
    score_other = np.arange(ni, len(A))
    if len(score_other) > 0:
        _x36_ode_fit_score(P, C, npar, nchild, fit_all, score_other, yi, S)
    return S


def _x36_start(F, yi, seed):
    mu = np.mean(F[0], axis=0, dtype=np.float64)
    sd = np.std(F[0], axis=0, dtype=np.float64) + 1e-6
    Z = [(f.astype(np.float64) - mu) / sd for f in F]

    def mk():
        return LogisticRegression(C=0.05, max_iter=500)

    b0 = np.empty(len(yi), dtype=np.float64)
    skf = StratifiedKFold(5, shuffle=True, random_state=seed + 3000)
    for a, b in skf.split(np.zeros(len(yi), dtype=np.int8), yi):
        b0[b] = mk().fit(Z[0][a], yi[a]).decision_function(Z[0][b])

    g = mk().fit(Z[0], yi)
    return [b0] + [g.decision_function(z) for z in Z[1:]]


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    seed = int(seed)
    others = list(others)
    parts = [Xi, Xv] + others
    lens = np.cumsum([0] + [len(z) for z in parts]).astype(np.int64)
    A = np.vstack(parts)
    ni = len(Xi)

    nlev = {j: len(np.unique(Xi[:, j])) for j in num}
    T = _x36_make_T(A, Xi, yi, num, cat, seed, nlev)
    S = _x36_ode_scores(A, yi, num, nlev, ni, seed)
    ST = S.T

    F = []
    for k in range(len(parts)):
        a, b = int(lens[k]), int(lens[k + 1])
        F.append(
            np.hstack([T[a:b], ST[a:b]]).astype(np.float32)
        )

    del T, S, ST, A
    starts = _x36_start(F, yi, seed)

    par = dict(
        objective="binary",
        metric="auc",
        learning_rate=0.03,
        num_leaves=6,
        max_depth=4,
        min_data_in_leaf=300,
        bagging_fraction=0.8,
        bagging_freq=1,
        feature_fraction=0.3,
        lambda_l2=20.0,
        max_bin=511,
        seed=seed,
        verbose=-1,
    )

    d = lgb.Dataset(F[0], yi, init_score=starts[0])
    v = lgb.Dataset(F[1], yv, reference=d, init_score=starts[1])
    m = lgb.train(
        par,
        d,
        5000,
        valid_sets=[v],
        callbacks=[lgb.early_stopping(200, verbose=False)],
    )

    out = [
        _x36_sigmoid(b + m.predict(f, raw_score=True))
        for f, b in zip(F[2:], starts[2:])
    ]
    raw_v = m.predict(F[1], raw_score=True)
    info = dict(
        best_iteration=int(m.best_iteration),
        start_auc_inner=round(float(auc(yv, starts[1])), 6),
        auc_inner=round(float(auc(yv, starts[1] + raw_v)), 6),
        n_features=int(F[0].shape[1]),
    )
    return out, info


NAME += "_b5"


if __name__ == "__main__":
    main()
