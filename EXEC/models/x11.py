import numpy as np
import lightgbm as lgb

NAME = "x11_add_pair"
PIP = []


def _build(X, num):
    X = np.asarray(X, dtype=np.float64)
    V = X[:, num]
    fl = np.zeros(V.shape, dtype=np.float64)
    if V.size:
        ok = np.isfinite(V)
        whole = np.zeros(V.shape, dtype=bool)
        whole[ok] = np.abs(V[ok] - np.rint(V[ok])) < 1e-6
        fl[whole] = 1.0
    return X, np.concatenate((X, fl), axis=1)


def _params(seed, depth, lr, boost_from_average):
    s = int(seed) & 0x7fffffff
    return {
        "objective": "binary",
        "boosting_type": "gbdt",
        "metric": "auc",
        "max_depth": depth,
        "num_leaves": 1 << depth,
        "learning_rate": lr,
        "feature_fraction": 0.3,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "max_bin": 255,
        "boost_from_average": boost_from_average,
        "num_threads": 4,
        "verbosity": -1,
        "seed": s,
        "feature_fraction_seed": s + 1,
        "bagging_seed": s + 2,
        "data_random_seed": s + 3,
        "deterministic": True,
        "force_col_wise": True,
    }


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    s = 42 if seed is None else int(seed)
    y = np.asarray(yi, dtype=np.float64)
    yv = np.asarray(yv, dtype=np.float64)

    Xr, Xa = _build(Xi, num)
    Vr, Va = _build(Xv, num)

    dtr1 = lgb.Dataset(Xr, label=y, categorical_feature=cat)
    dv1 = lgb.Dataset(Vr, label=yv, reference=dtr1, categorical_feature=cat)

    bst1 = lgb.train(
        _params(s, 1, 0.05, True),
        dtr1,
        num_boost_round=1500,
        valid_sets=[dv1],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    bi1 = int(getattr(bst1, "best_iteration", 0) or bst1.current_iteration())
    bi1 = max(1, bi1)

    s1_tr = bst1.predict(Xr, raw_score=True, num_iteration=bi1)
    s1_v = bst1.predict(Vr, raw_score=True, num_iteration=bi1)
    del dtr1, dv1

    dtr2 = lgb.Dataset(Xa, label=y, categorical_feature=cat)
    dtr2.set_init_score(s1_tr)
    dv2 = lgb.Dataset(Va, label=yv, reference=dtr2, categorical_feature=cat)
    dv2.set_init_score(s1_v)

    bst2 = lgb.train(
        _params(s + 100, 2, 0.03, False),
        dtr2,
        num_boost_round=2500,
        valid_sets=[dv2],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    bi2 = int(getattr(bst2, "best_iteration", 0) or bst2.current_iteration())
    bi2 = max(1, bi2)
    del dtr2, dv2

    preds = []
    for O in others:
        Or, Oa = _build(O, num)
        r1 = bst1.predict(Or, raw_score=True, num_iteration=bi1)
        r2 = bst2.predict(Oa, raw_score=True, num_iteration=bi2)
        z = np.clip(r1 + r2, -40.0, 40.0)
        preds.append(1.0 / (1.0 + np.exp(-z)))

    info = {
        "best_iteration": bi2,
        "best_iteration_stage1": bi1,
        "best_iteration_stage2": bi2,
    }
    return preds, info
