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
CODE = "d497dbcde402"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
BAGS = 5  # build_kernel.py sets 5 for bagged kernels: 5 inner splits per outer fold, probabilities averaged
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


def run(X, y, Xt, num, cat, fold, seed, out, digest, fold_list=range(5)):
    """Saves every finished fold, so a restarted kernel in the same folder resumes."""
    oof, test, info = np.full(len(y), np.nan), np.zeros(len(Xt)), []
    for f in fold_list:
        tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        rows, pvas, ptes = [], [], []
        for b in range(BAGS):
            i, v = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=2000 + f + 100 * b).split(tr, y[tr]))
            i, v = tr[i], tr[v]
            path, key = f"{out}/{NAME}_s{seed}_fold{f}_bag{b}.npz", f"{digest}-{CODE}-{seed}-{len(Xt)}"
            if os.path.exists(path) and str(np.load(path)["key"]) == key:
                z = np.load(path)
                p1, p2, row = z["pva"], z["pte"], json.loads(str(z["row"]))
            else:
                t0 = time.time()
                (p1, p2), extra = fit_predict(X[i].copy(), y[i].copy(), X[v].copy(), y[v].copy(), [X[va].copy(), Xt.copy()], list(num), list(cat), seed + f + 100 * b)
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
        test += pte / len(fold_list)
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
    p, pt, info = run(X, y, Xt, num, cat, fold, a.seed, a.out, digest)
    res = dict(experiment=NAME, seed=a.seed, split_digest=digest, **summarize(y, fold, p, old), folds=info, submitted=False,
               minutes=round((time.time() - t0) / 60, 1))
    pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=p)).to_csv(f"{a.out}/{NAME}_oof.csv", index=False)
    pd.DataFrame(dict(id=test.id, attrition=pt)).to_csv(f"{a.out}/{NAME}_test.csv", index=False)
    with open(f"{a.out}/{NAME}_result.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("MODEL_RESULT=" + json.dumps(res), flush=True)


# ---- model x10 ----
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

NAME = "cb_x10_te"
PIP = []
M = 20.0
NF = 5

def _base(A, num):
    V = np.asarray(A)[:, num]
    n, m = V.shape
    F = np.empty((n, 4 * m), dtype=np.float32)
    F[:, :m] = V
    F[:, m:2*m] = (np.isfinite(V) & (np.abs(V - np.rint(V)) < 1e-6))
    z = V * 10.0
    good = np.isfinite(z)
    zd = np.rint(np.where(good, z, 0.0))
    D = np.mod(zd, 10.0)
    D[~good] = -1.0
    F[:, 2*m:3*m] = D
    K = np.rint(np.where(good, z, -9.0e18)).astype(np.int64)
    return F, K

def _to_df(A, F, cat):
    df = pd.DataFrame(F)
    base = F.shape[1]
    for q, j in enumerate(cat):
        c = np.asarray(A[:, j], dtype=np.float64)
        ci = np.rint(np.nan_to_num(
            c, nan=-1.0, posinf=-1.0, neginf=-1.0
        )).astype(np.int64)
        ci[ci < 0] = -1
        df[base + q] = ci.astype(str)
    return df

def _add_te(F, K, uxs, encs, prior_logit, m):
    for j, (u, e) in enumerate(zip(uxs, encs)):
        k = K[:, j]
        idx = np.searchsorted(u, k)
        ii = np.minimum(idx, u.size - 1)
        ok = (idx < u.size) & (u[ii] == k)
        out = np.full(k.shape, prior_logit, dtype=np.float32)
        out[ok] = e[ii[ok]]
        F[:, 3*m + j] = out

def _train(tr, va, cat_idx, yi, yv, seed):
    params = dict(
        iterations=2000, learning_rate=0.05, depth=5,
        grow_policy="SymmetricTree", bootstrap_type="Bayesian",
        bagging_temperature=1.0, loss_function="Logloss",
        eval_metric="AUC", random_seed=int(seed),
        l2_leaf_reg=3.0, max_ctr_complexity=1,
        od_type="Iter", od_wait=100, use_best_model=True,
        verbose=False, allow_writing_files=False
    )
    try:
        model = CatBoostClassifier(
            task_type="GPU", devices="0", **params
        )
        model.fit(tr, yi, cat_features=cat_idx, eval_set=(va, yv))
        dev = "GPU"
    except Exception:
        model = CatBoostClassifier(
            task_type="CPU", thread_count=-1, **params
        )
        model.fit(tr, yi, cat_features=cat_idx, eval_set=(va, yv))
        dev = "CPU"
    return model, dev

def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    Xi = np.asarray(Xi)
    Xv = np.asarray(Xv)
    yi = np.asarray(yi).astype(np.int64)
    yv = np.asarray(yv).astype(np.int64)
    yf = yi.astype(np.float64)
    n, m = len(yi), len(num)

    rng = np.random.RandomState(int(seed) & 0x7fffffff)
    fold = np.empty(n, dtype=np.int8)
    for cls in (0, 1):
        ids = np.flatnonzero(yi == cls)
        rng.shuffle(ids)
        fold[ids] = (np.arange(ids.size) % NF).astype(np.int8)

    Fxi, Kxi = _base(Xi, num)
    prior_p = float(np.clip(yf.mean(), 1e-6, 1.0 - 1e-6))
    prior_logit = float(np.log(prior_p / (1.0 - prior_p)))
    tot_pos = int(yi.sum())
    uxs, encs = [], []

    for j in range(m):
        u, inv = np.unique(Kxi[:, j], return_inverse=True)
        cnt = np.bincount(inv, minlength=u.size).astype(np.float64)
        pos = np.bincount(inv, weights=yf, minlength=u.size)
        col = np.empty(n, dtype=np.float32)
        for f in range(NF):
            vm = (fold == f)
            cf = np.bincount(inv[vm], minlength=u.size).astype(np.float64)
            pf = np.bincount(inv[vm], weights=yf[vm], minlength=u.size)
            co = cnt - cf
            po = pos - pf
            nf = int(vm.sum())
            bp = (tot_pos - int(yi[vm].sum())) / max(n - nf, 1)
            pr = np.clip((po + M * bp) / (co + M), 1e-6, 1.0 - 1e-6)
            ee = np.log(pr / (1.0 - pr))
            col[vm] = ee[inv[vm]].astype(np.float32)
        Fxi[:, 3*m + j] = col
        pr = np.clip((pos + M * prior_p) / (cnt + M), 1e-6, 1.0 - 1e-6)
        ee = np.log(pr / (1.0 - pr)).astype(np.float32)
        uxs.append(u)
        encs.append(ee)

    df_tr = _to_df(Xi, Fxi, cat)
    del Fxi, Kxi

    Fv, Kv = _base(Xv, num)
    _add_te(Fv, Kv, uxs, encs, prior_logit, m)
    df_va = _to_df(Xv, Fv, cat)
    del Fv, Kv

    cat_idx = list(range(4 * m, 4 * m + len(cat)))
    model, dev = _train(df_tr, df_va, cat_idx, yi, yv, seed)
    del df_tr, df_va

    preds = []
    for A in others:
        A = np.asarray(A)
        F, K = _base(A, num)
        _add_te(F, K, uxs, encs, prior_logit, m)
        df = _to_df(A, F, cat)
        preds.append(np.asarray(model.predict_proba(df)[:, 1], dtype=np.float64))
        del F, K, df

    best = model.get_best_iteration()
    info = {
        "best_iteration": int(best) if best is not None else -1,
        "device": dev
    }
    return preds, info


NAME += "_b5"


if __name__ == "__main__":
    main()
