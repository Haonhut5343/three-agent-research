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
CODE = "9b2a74b45887"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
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


# ---- model x39 ----
"""x39: X-23 with a cyclic boosted additive-logit start on exact key levels.

Draft by D5 (round 117), reviewed by Claude: tests and timing only, logic unchanged.
"""
import lightgbm as lgb

NAME = "x39_cyclic_gamstart"
PIP = []
TRANSDUCTIVE = True

M_TE = 20.0
PAIRS = [(15, 17), (13, 17), (4, 15), (10, 16)]
LAM = 20.0
GAM_LR = 0.05
GAM_MAX_ROUNDS = 300
GAM_PATIENCE = 20
KERNEL_CENTER = 0.5
KERNEL_SIDE = 0.25


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _bin_column(j, z, ref):
    if ref["nlev"][j] > 20:
        return np.searchsorted(ref["edges"][j], z, side="right")
    return np.round(z).astype(np.int64) + 1


def _iter_keys(A, num, cat, ref):
    nums = set(num)
    for j in range(A.shape[1]):
        yield A[:, j], (j in nums)

    for j in num:
        if ref["decimal"][j]:
            t = np.round(A[:, j] * 10.0).astype(np.int64)
            yield t // 10, True
            yield t % 10, False

    q = np.round(A[:, ref["income"]]).astype(np.int64)
    yield q // 100 % 10, False
    yield q % 100, False
    lg = np.floor(np.log10(np.maximum(q, 1))).astype(np.int64)
    yield q // (10 ** np.maximum(lg - 2, 0)), False

    for a, b in PAIRS:
        ka = _bin_column(a, A[:, a], ref)
        kb = _bin_column(b, A[:, b], ref)
        yield ka * 1000 + kb, False


def features(Xi, yi, Xv, others, num, cat, seed):
    """Raw nested target encodings for LightGBM plus compact exact-level key codes."""
    segs = [Xi, Xv] + list(others)
    lens = np.cumsum([0] + [len(z) for z in segs])
    A = np.vstack(segs)

    nlev = {j: len(np.unique(Xi[:, j])) for j in num}
    income = max(nlev, key=nlev.get)
    decimal = {
        j: bool(np.any(np.abs(Xi[:, j] - np.round(Xi[:, j])) > 1e-6))
        for j in num
    }
    edges = {}
    qs = np.linspace(0.0, 1.0, 21)[1:-1]
    for j in num:
        if nlev[j] > 20:
            edges[j] = np.unique(np.quantile(Xi[:, j], qs))
        else:
            edges[j] = np.empty(0, dtype=np.float64)

    ref = dict(nlev=nlev, income=income, decimal=decimal, edges=edges)
    m = A.shape[1] + 2 * sum(decimal.values()) + 3 + len(PAIRS)

    codes = np.empty((m, len(A)), dtype=np.int32)
    n_levels = []
    ordered = []

    for j, (key, is_ordered) in enumerate(_iter_keys(A, num, cat, ref)):
        vals, inv = np.unique(key, return_inverse=True)
        codes[j] = inv.astype(np.int32, copy=False)
        n_levels.append(len(vals))
        ordered.append(bool(is_ordered))

    del A
    nA = codes.shape[1]
    ni = len(Xi)
    T = np.empty((m, nA), dtype=np.float32)

    for a, b in StratifiedKFold(
        5, shuffle=True, random_state=seed + 4000
    ).split(Xi, yi):
        ya = yi[a]
        pr = float(ya.mean())
        for j in range(m):
            L = n_levels[j]
            c = codes[j, :ni]
            nn = np.bincount(c[a], minlength=L)
            ss = np.bincount(c[a], weights=ya, minlength=L)
            p = (ss + M_TE * pr) / (nn + M_TE)
            lo = np.log(p / (1.0 - p))
            T[j, b] = lo[c[b]]

    pr = float(yi.mean())
    for j in range(m):
        L = n_levels[j]
        c = codes[j, :ni]
        nn = np.bincount(c, minlength=L)
        ss = np.bincount(c, weights=yi, minlength=L)
        p = (ss + M_TE * pr) / (nn + M_TE)
        lo = np.log(p / (1.0 - p))
        T[j, ni:] = lo[codes[j, ni:]]

    T_cuts = [T[:, lens[i]:lens[i + 1]].T for i in range(len(segs))]
    K_cuts = [codes[:, lens[i]:lens[i + 1]] for i in range(len(segs))]
    return T_cuts, K_cuts, n_levels, ordered


def _derivatives(F, y, e, p, g, w):
    np.negative(F, out=e)
    np.exp(e, out=e)
    e += 1.0
    np.reciprocal(e, out=p)
    np.subtract(p, y, out=g)
    np.subtract(1.0, p, out=w)
    w *= p


def _gam_core(tr_codes, y, n_levels, ordered, n_rounds,
              val_codes=None, yval=None):
    y = np.asarray(y, dtype=np.float64)
    m, n = tr_codes.shape
    active = [j for j in range(m) if n_levels[j] > 1]
    fs = [np.zeros(n_levels[j], dtype=np.float64) if n_levels[j] > 1 else None
          for j in range(m)]

    prior = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    b = float(np.log(prior / (1.0 - prior)))
    Ftr = np.full(n, b, dtype=np.float64)

    Fv = None
    if val_codes is not None:
        Fv = np.full(val_codes.shape[1], b, dtype=np.float64)

    e = np.empty(n, dtype=np.float64)
    p = np.empty(n, dtype=np.float64)
    g = np.empty(n, dtype=np.float64)
    w = np.empty(n, dtype=np.float64)

    best_auc = -np.inf
    best_round = 0
    bad = 0

    for r in range(1, n_rounds + 1):
        _derivatives(Ftr, y, e, p, g, w)
        den = float(w.sum()) + 1e-12
        delta = -GAM_LR * float(g.sum()) / den
        b += delta
        Ftr += delta
        if Fv is not None:
            Fv += delta

        for j in active:
            _derivatives(Ftr, y, e, p, g, w)
            c = tr_codes[j]
            L = n_levels[j]
            sg = np.bincount(c, weights=g, minlength=L)
            sw = np.bincount(c, weights=w, minlength=L)
            f = fs[j]

            delta = -GAM_LR * (sg + LAM * f) / (sw + LAM)

            if ordered[j] and L > 1:
                sm = KERNEL_CENTER * delta
                sm[1:] += KERNEL_SIDE * delta[:-1]
                sm[:-1] += KERNEL_SIDE * delta[1:]
                sm[0] += KERNEL_SIDE * delta[0]
                sm[-1] += KERNEL_SIDE * delta[-1]
                delta = sm

            f += delta
            Ftr += delta[c]
            if Fv is not None:
                Fv += delta[val_codes[j]]

        if Fv is not None:
            score = auc(yval, Fv)
            if score > best_auc:
                best_auc = score
                best_round = r
                bad = 0
            else:
                bad += 1
                if bad >= GAM_PATIENCE:
                    break

    return b, fs, active, best_round, best_auc


def _gam_predict(b, fs, active, pred_codes):
    out = []
    for pc in pred_codes:
        z = np.full(pc.shape[1], b, dtype=np.float64)
        for j in active:
            z += fs[j][pc[j]]
        out.append(z)
    return out


def _gam_fit_predict(tr_codes, y, pred_codes, n_levels, ordered, n_rounds):
    b, fs, active, _, _ = _gam_core(
        tr_codes, y, n_levels, ordered, n_rounds
    )
    return _gam_predict(b, fs, active, pred_codes)


def _choose_rounds(tr_codes, y, val_codes, yval, n_levels, ordered):
    _, _, _, best_round, _ = _gam_core(
        tr_codes, y, n_levels, ordered, GAM_MAX_ROUNDS,
        val_codes=val_codes, yval=yval
    )
    return best_round


def _start(K_cuts, yi, n_levels, ordered, n_rounds, seed):
    X0 = K_cuts[0]
    b0 = np.empty(len(yi), dtype=np.float64)

    for a, b in StratifiedKFold(
        5, shuffle=True, random_state=seed + 3000
    ).split(X0.T, yi):
        pred = _gam_fit_predict(
            X0[:, a], yi[a], [X0[:, b]], n_levels, ordered, n_rounds
        )
        b0[b] = pred[0]

    rest = _gam_fit_predict(
        X0, yi, K_cuts[1:], n_levels, ordered, n_rounds
    )
    return [b0] + rest


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    T_cuts, K_cuts, n_levels, ordered = features(
        Xi, yi, Xv, others, num, cat, seed
    )

    n_rounds = _choose_rounds(
        K_cuts[0], yi, K_cuts[1], yv, n_levels, ordered
    )
    s = _start(K_cuts, yi, n_levels, ordered, n_rounds, seed)

    segs = [Xi, Xv] + list(others)
    Z = [
        np.hstack([X, t]).astype(np.float32)
        for X, t in zip(segs, T_cuts)
    ]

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

    d = lgb.Dataset(Z[0], yi, categorical_feature=cat, init_score=s[0])
    m = lgb.train(
        par,
        d,
        5000,
        valid_sets=[lgb.Dataset(Z[1], yv, reference=d, init_score=s[1])],
        callbacks=[lgb.early_stopping(200, verbose=False)],
    )

    out = [
        sigmoid(b + m.predict(z, raw_score=True))
        for z, b in zip(Z[2:], s[2:])
    ]

    info = dict(
        best_iteration=m.best_iteration,
        start_rounds=int(n_rounds),
        start_auc_inner=round(float(auc(yv, s[1])), 6),
        auc_inner=round(
            float(auc(yv, s[1] + m.predict(Z[1], raw_score=True))), 6
        ),
    )
    return out, info


if __name__ == "__main__":
    main()
