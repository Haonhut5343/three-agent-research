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
