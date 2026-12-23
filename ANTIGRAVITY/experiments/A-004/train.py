"""A-004 — Leakage-controlled tree baseline B (replaces C-002) and token-vs-raw CatBoost contrast.

Models (MODEL_SEED = 1001, independent of split seed 42):
  1. catboost_token  (part of B; all 27 features tokenized as strings, unseen -> "__UNK__")
  2. catboost_raw    (matched control for token-vs-raw contrast; 20 float32 + 7 string cats)
  3. lgbm_shallow    (part of B; 20 float32 + 7 pandas Categorical, unseen -> NaN)
  4. hgb_ordinal     (part of B; 20 float32 + 7 OrdinalEncoder, unseen -> NaN)

Strict leakage control:
  - Canonical CV: sklearn==1.6.1 StratifiedKFold(n_splits=5, shuffle=True, random_state=42).
  - For CatBoost and LightGBM: inner 90/10 StratifiedShuffleSplit(random_state=2000+fold) inside
    outer train fold tr for early stopping and encoder/vocabulary fitting.
  - For HistGradientBoosting: OrdinalEncoder fit strictly on outer train fold tr; internal
    early_stopping=True with validation_fraction=0.1 inside tr.
  - Outer validation fold va is NEVER passed to eval_set or any encoder.

Saves private OOF CSVs (id,fold,y,p_yes) and test prediction CSVs to /kaggle/working/.
No submission is performed.
"""
import gc
import glob
import hashlib
import json
import os
import platform
import time

import catboost
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from catboost import CatBoostClassifier, Pool
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import OrdinalEncoder

MODEL_SEED = 1001
CATBOOST_TIME_CAP_SEC = 420.0


def find_file(name: str) -> str:
    p = f"/kaggle/input/competitions/playground-series-s6e12/{name}"
    if os.path.exists(p):
        return p
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"Could not find {name} under /kaggle/input")
    return hits[0]


def compute_split_digest(ids: np.ndarray, folds: np.ndarray, y: np.ndarray) -> str:
    order = np.argsort(ids, kind="mergesort")
    h = hashlib.sha256()
    for i in order:
        h.update(f"{int(ids[i])},{int(folds[i])},{int(y[i])}\n".encode("utf-8"))
    return h.hexdigest()


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rank_norm(a: np.ndarray) -> np.ndarray:
    return rankdata(a, method="average") / float(len(a))


def map_unseen_to_unk(tr_series: pd.Series, *others: pd.Series):
    tr_s = tr_series.astype(str)
    seen = set(tr_s.unique())
    out = [tr_s]
    for s in others:
        ss = s.astype(str)
        out.append(ss.where(ss.isin(seen), "__UNK__"))
    return out


def paired_stratified_bootstrap(
    y: np.ndarray,
    fold_arr: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray | None = None,
    n_rep: int = 2000,
    seed: int = 2031,
):
    rng = np.random.default_rng(seed)
    strata_indices = []
    for f in range(5):
        for lbl in (0, 1):
            strata_indices.append(np.flatnonzero((fold_arr == f) & (y == lbl)))

    # Use fast vectorized rank-based AUC on sampled strata? No, standard roc_auc_score is ~0.12s/rep * 2000 = 240s;
    # exact sorted Mann-Whitney AUC in numpy is ~5-10x faster.
    def fast_auc(yt: np.ndarray, st: np.ndarray) -> float:
        r = rankdata(st, method="average")
        pos = yt == 1
        n1 = float(pos.sum())
        n0 = float(len(yt) - pos.sum())
        return float((r[pos].sum() - n1 * (n1 + 1.0) * 0.5) / (n1 * n0))

    vals = np.empty(n_rep, dtype=np.float64)
    for b in range(n_rep):
        idx = np.concatenate([rng.choice(si, size=len(si), replace=True) for si in strata_indices])
        yt = y[idx]
        if score_b is None:
            vals[b] = fast_auc(yt, score_a[idx])
        else:
            vals[b] = fast_auc(yt, score_a[idx]) - fast_auc(yt, score_b[idx])

    return {
        "n_replicates": n_rep,
        "seed": seed,
        "strata": "fold x y (10 strata)",
        "lower95": float(np.quantile(vals, 0.025)),
        "upper95": float(np.quantile(vals, 0.975)),
        "lower90_one_sided": float(np.quantile(vals, 0.10)),
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
    }


def save_oof_and_test(wd: str, name: str, ids_tr, fold_arr, y, oof, ids_te, test_pred):
    assert len(oof) == 699689 and np.all(np.isfinite(oof))
    assert np.all((oof >= 0.0) & (oof <= 1.0)), f"OOF out of [0,1] for {name}"
    assert len(test_pred) == 299867 and np.all(np.isfinite(test_pred))

    oof_path = os.path.join(wd, f"a004_oof_{name}.csv")
    pd.DataFrame({"id": ids_tr, "fold": fold_arr, "y": y, "p_yes": oof}).to_csv(oof_path, index=False)

    test_path = os.path.join(wd, f"a004_test_{name}.csv")
    pd.DataFrame({"id": ids_te, "attrition": np.clip(test_pred, 0.0, 1.0)}).to_csv(test_path, index=False)

    return {
        "oof_file": os.path.basename(oof_path),
        "oof_sha256": file_sha256(oof_path),
        "test_file": os.path.basename(test_path),
        "test_sha256": file_sha256(test_path),
    }


def main() -> None:
    t0 = time.time()
    assert sklearn.__version__ == "1.6.1", f"Expected sklearn==1.6.1, got {sklearn.__version__}"

    train = pd.read_csv(find_file("train.csv"))
    test = pd.read_csv(find_file("test.csv"))
    assert train.shape == (699689, 29), f"Unexpected train shape: {train.shape}"
    assert test.shape == (299867, 28), f"Unexpected test shape: {test.shape}"

    target_col, id_col = "attrition", "id"
    ids_tr = train[id_col].to_numpy(dtype=np.int64)
    ids_te = test[id_col].to_numpy(dtype=np.int64)
    y = (train[target_col].astype(str).str.lower() == "yes").astype(np.int64).to_numpy()
    assert int(y.sum()) == 124487

    feats = [c for c in train.columns if c not in (id_col, target_col)]
    cat_cols = [c for c in feats if train[c].dtype == object or str(train[c].dtype) == "bool"]
    num_cols = [c for c in feats if c not in cat_cols]
    cat_indices = [feats.index(c) for c in cat_cols]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(len(train)), y))
    fold_arr = np.full(len(train), -1, dtype=np.int64)
    for f, (_, va) in enumerate(folds):
        fold_arr[va] = f
    split_digest = compute_split_digest(ids_tr, fold_arr, y)
    print(f"Split digest: {split_digest} | num={len(num_cols)} cat={len(cat_cols)}", flush=True)

    gpu = False
    try:
        import torch
        gpu = bool(torch.cuda.is_available())
    except Exception:
        pass
    print(f"GPU available: {gpu}", flush=True)

    # Pre-split inner train/val indices strictly inside each outer training fold
    inner_splits = []
    for f, (tr, _) in enumerate(folds):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=2000 + f)
        itr_rel, iva_rel = next(sss.split(np.zeros(len(tr)), y[tr]))
        inner_splits.append((tr[itr_rel], tr[iva_rel]))

    oof_dict = {}
    test_dict = {}
    fold_auc_dict = {}
    best_iters_dict = {}
    wall_dict = {}

    cb_params = dict(
        iterations=1500,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=3.0,
        random_seed=MODEL_SEED,
        loss_function="Logloss",
        eval_metric="AUC",
        verbose=False,
        allow_writing_files=False,
    )
    if gpu:
        cb_params["task_type"] = "GPU"

    # ---- Model 1: catboost_token ----
    t_m = time.time()
    oof = np.zeros(len(train), dtype=np.float64)
    tpred = np.zeros(len(test), dtype=np.float64)
    faucs, biters = [], []
    all_cat_idx = list(range(len(feats)))
    for f, (_, va) in enumerate(folds):
        tf = time.time()
        itr, iva = inner_splits[f]
        X_itr = pd.DataFrame(index=range(len(itr)))
        X_iva = pd.DataFrame(index=range(len(iva)))
        X_va = pd.DataFrame(index=range(len(va)))
        X_te = pd.DataFrame(index=range(len(test)))
        for c in feats:
            a, b, d, e = map_unseen_to_unk(
                train[c].iloc[itr], train[c].iloc[iva], train[c].iloc[va], test[c]
            )
            X_itr[c] = a.to_numpy()
            X_iva[c] = b.to_numpy()
            X_va[c] = d.to_numpy()
            X_te[c] = e.to_numpy()

        model = CatBoostClassifier(**cb_params)
        model.fit(
            Pool(X_itr, y[itr], cat_features=all_cat_idx),
            eval_set=Pool(X_iva, y[iva], cat_features=all_cat_idx),
            use_best_model=True,
            early_stopping_rounds=100,
        )
        p_va = model.predict_proba(Pool(X_va, cat_features=all_cat_idx))[:, 1]
        p_te = model.predict_proba(Pool(X_te, cat_features=all_cat_idx))[:, 1]
        oof[va] = p_va
        tpred += p_te / 5.0
        auc = float(roc_auc_score(y[va], p_va))
        faucs.append(auc)
        biters.append(int(model.get_best_iteration()))
        ft = time.time() - tf
        print(f"[catboost_token] fold={f} auc={auc:.6f} best_iter={biters[-1]} fold_sec={ft:.1f}", flush=True)
        assert ft <= CATBOOST_TIME_CAP_SEC, f"catboost_token fold {f} exceeded cap {CATBOOST_TIME_CAP_SEC}s"
        del X_itr, X_iva, X_va, X_te, model
        gc.collect()

    oof_dict["catboost_token"] = oof
    test_dict["catboost_token"] = tpred
    fold_auc_dict["catboost_token"] = faucs
    best_iters_dict["catboost_token"] = biters
    wall_dict["catboost_token"] = round(float(time.time() - t_m), 3)

    # ---- Model 2: catboost_raw (matched control) ----
    t_m = time.time()
    oof = np.zeros(len(train), dtype=np.float64)
    tpred = np.zeros(len(test), dtype=np.float64)
    faucs, biters = [], []
    for f, (_, va) in enumerate(folds):
        tf = time.time()
        itr, iva = inner_splits[f]
        X_itr = pd.DataFrame(index=range(len(itr)))
        X_iva = pd.DataFrame(index=range(len(iva)))
        X_va = pd.DataFrame(index=range(len(va)))
        X_te = pd.DataFrame(index=range(len(test)))
        for c in feats:
            if c in cat_cols:
                a, b, d, e = map_unseen_to_unk(
                    train[c].iloc[itr], train[c].iloc[iva], train[c].iloc[va], test[c]
                )
                X_itr[c] = a.to_numpy()
                X_iva[c] = b.to_numpy()
                X_va[c] = d.to_numpy()
                X_te[c] = e.to_numpy()
            else:
                X_itr[c] = train[c].iloc[itr].to_numpy(dtype=np.float32)
                X_iva[c] = train[c].iloc[iva].to_numpy(dtype=np.float32)
                X_va[c] = train[c].iloc[va].to_numpy(dtype=np.float32)
                X_te[c] = test[c].to_numpy(dtype=np.float32)

        model = CatBoostClassifier(**cb_params)
        model.fit(
            Pool(X_itr, y[itr], cat_features=cat_indices),
            eval_set=Pool(X_iva, y[iva], cat_features=cat_indices),
            use_best_model=True,
            early_stopping_rounds=100,
        )
        p_va = model.predict_proba(Pool(X_va, cat_features=cat_indices))[:, 1]
        p_te = model.predict_proba(Pool(X_te, cat_features=cat_indices))[:, 1]
        oof[va] = p_va
        tpred += p_te / 5.0
        auc = float(roc_auc_score(y[va], p_va))
        faucs.append(auc)
        biters.append(int(model.get_best_iteration()))
        ft = time.time() - tf
        print(f"[catboost_raw] fold={f} auc={auc:.6f} best_iter={biters[-1]} fold_sec={ft:.1f}", flush=True)
        assert ft <= CATBOOST_TIME_CAP_SEC, f"catboost_raw fold {f} exceeded cap {CATBOOST_TIME_CAP_SEC}s"
        del X_itr, X_iva, X_va, X_te, model
        gc.collect()

    oof_dict["catboost_raw"] = oof
    test_dict["catboost_raw"] = tpred
    fold_auc_dict["catboost_raw"] = faucs
    best_iters_dict["catboost_raw"] = biters
    wall_dict["catboost_raw"] = round(float(time.time() - t_m), 3)

    # ---- Model 3: lgbm_shallow ----
    t_m = time.time()
    oof = np.zeros(len(train), dtype=np.float64)
    tpred = np.zeros(len(test), dtype=np.float64)
    faucs, biters = [], []
    for f, (_, va) in enumerate(folds):
        tf = time.time()
        itr, iva = inner_splits[f]
        X_itr = train[feats].iloc[itr].copy()
        X_iva = train[feats].iloc[iva].copy()
        X_va = train[feats].iloc[va].copy()
        X_te = test[feats].copy()
        for c in cat_cols:
            cats_itr = pd.Index(X_itr[c].astype(str).unique())
            X_itr[c] = pd.Categorical(X_itr[c].astype(str), categories=cats_itr)
            X_iva[c] = pd.Categorical(X_iva[c].astype(str), categories=cats_itr)
            X_va[c] = pd.Categorical(X_va[c].astype(str), categories=cats_itr)
            X_te[c] = pd.Categorical(X_te[c].astype(str), categories=cats_itr)
        for c in num_cols:
            X_itr[c] = X_itr[c].astype(np.float32)
            X_iva[c] = X_iva[c].astype(np.float32)
            X_va[c] = X_va[c].astype(np.float32)
            X_te[c] = X_te[c].astype(np.float32)

        model = lgb.LGBMClassifier(
            n_estimators=2000,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=4,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=MODEL_SEED,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_itr,
            y[itr],
            eval_set=[(X_iva, y[iva])],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        p_va = model.predict_proba(X_va)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]
        oof[va] = p_va
        tpred += p_te / 5.0
        auc = float(roc_auc_score(y[va], p_va))
        faucs.append(auc)
        biters.append(int(model.best_iteration_))
        print(f"[lgbm_shallow] fold={f} auc={auc:.6f} best_iter={biters[-1]} fold_sec={time.time()-tf:.1f}", flush=True)
        del X_itr, X_iva, X_va, X_te, model
        gc.collect()

    oof_dict["lgbm_shallow"] = oof
    test_dict["lgbm_shallow"] = tpred
    fold_auc_dict["lgbm_shallow"] = faucs
    best_iters_dict["lgbm_shallow"] = biters
    wall_dict["lgbm_shallow"] = round(float(time.time() - t_m), 3)

    # ---- Model 4: hgb_ordinal ----
    t_m = time.time()
    oof = np.zeros(len(train), dtype=np.float64)
    tpred = np.zeros(len(test), dtype=np.float64)
    faucs, biters = [], []
    for f, (tr, va) in enumerate(folds):
        tf = time.time()
        oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
        X_tr_arr = np.empty((len(tr), len(feats)), dtype=np.float32)
        X_va_arr = np.empty((len(va), len(feats)), dtype=np.float32)
        X_te_arr = np.empty((len(test), len(feats)), dtype=np.float32)

        tr_cat_str = train[cat_cols].iloc[tr].astype(str)
        va_cat_str = train[cat_cols].iloc[va].astype(str)
        te_cat_str = test[cat_cols].astype(str)
        tr_cat_enc = oe.fit_transform(tr_cat_str).astype(np.float32)
        va_cat_enc = oe.transform(va_cat_str).astype(np.float32)
        te_cat_enc = oe.transform(te_cat_str).astype(np.float32)

        cat_pos = {c: i for i, c in enumerate(cat_cols)}
        for j, c in enumerate(feats):
            if c in cat_pos:
                k = cat_pos[c]
                X_tr_arr[:, j] = tr_cat_enc[:, k]
                X_va_arr[:, j] = va_cat_enc[:, k]
                X_te_arr[:, j] = te_cat_enc[:, k]
            else:
                X_tr_arr[:, j] = train[c].iloc[tr].to_numpy(dtype=np.float32)
                X_va_arr[:, j] = train[c].iloc[va].to_numpy(dtype=np.float32)
                X_te_arr[:, j] = test[c].to_numpy(dtype=np.float32)

        model = HistGradientBoostingClassifier(
            max_iter=500,
            learning_rate=0.05,
            max_depth=3,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=MODEL_SEED,
            categorical_features=cat_indices,
        )
        model.fit(X_tr_arr, y[tr])
        p_va = model.predict_proba(X_va_arr)[:, 1]
        p_te = model.predict_proba(X_te_arr)[:, 1]
        oof[va] = p_va
        tpred += p_te / 5.0
        auc = float(roc_auc_score(y[va], p_va))
        faucs.append(auc)
        biters.append(int(model.n_iter_))
        print(f"[hgb_ordinal] fold={f} auc={auc:.6f} n_iter={biters[-1]} fold_sec={time.time()-tf:.1f}", flush=True)
        del X_tr_arr, X_va_arr, X_te_arr, model
        gc.collect()

    oof_dict["hgb_ordinal"] = oof
    test_dict["hgb_ordinal"] = tpred
    fold_auc_dict["hgb_ordinal"] = faucs
    best_iters_dict["hgb_ordinal"] = biters
    wall_dict["hgb_ordinal"] = round(float(time.time() - t_m), 3)

    # ---- Baseline B = mean R of (catboost_token, lgbm_shallow, hgb_ordinal) ----
    b_models = ["catboost_token", "lgbm_shallow", "hgb_ordinal"]
    oof_B = np.mean([rank_norm(oof_dict[m]) for m in b_models], axis=0)
    test_B = np.mean([rank_norm(test_dict[m]) for m in b_models], axis=0)
    b_fold_auc = [float(roc_auc_score(y[va], oof_B[va])) for _, va in folds]
    b_oof_auc = float(roc_auc_score(y, oof_B))

    per_model_oof_auc = {k: float(roc_auc_score(y, v)) for k, v in oof_dict.items()}
    token_minus_raw_fold = [
        float(a - b) for a, b in zip(fold_auc_dict["catboost_token"], fold_auc_dict["catboost_raw"])
    ]
    token_minus_raw_oof = float(per_model_oof_auc["catboost_token"] - per_model_oof_auc["catboost_raw"])

    print("Running paired stratified bootstrap (2000 reps, seed 2031)...", flush=True)
    tok_raw_boot = paired_stratified_bootstrap(
        y, fold_arr, oof_dict["catboost_token"], oof_dict["catboost_raw"], n_rep=2000, seed=2031
    )
    b_boot = paired_stratified_bootstrap(y, fold_arr, oof_B, None, n_rep=2000, seed=2031)

    wd = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
    saved_files = {}
    for name in ["catboost_token", "catboost_raw", "lgbm_shallow", "hgb_ordinal"]:
        saved_files[name] = save_oof_and_test(wd, name, ids_tr, fold_arr, y, oof_dict[name], ids_te, test_dict[name])
    saved_files["B"] = save_oof_and_test(wd, "B", ids_tr, fold_arr, y, oof_B, ids_te, test_B)

    output = {
        "stage": "A-004",
        "split_digest": split_digest,
        "model_seed": MODEL_SEED,
        "gpu_available": gpu,
        "catboost_time_cap_sec_per_fold": CATBOOST_TIME_CAP_SEC,
        "per_model_oof_auc": per_model_oof_auc,
        "per_model_fold_auc": fold_auc_dict,
        "best_iterations_per_fold": best_iters_dict,
        "per_model_wall_sec": wall_dict,
        "B_baseline": {
            "members": b_models,
            "oof_auc": b_oof_auc,
            "fold_auc": b_fold_auc,
            "bootstrap": b_boot,
        },
        "token_minus_raw": {
            "oof_delta": token_minus_raw_oof,
            "fold_deltas": token_minus_raw_fold,
            "positive_folds": int(sum(d > 0 for d in token_minus_raw_fold)),
            "bootstrap": tok_raw_boot,
        },
        "private_oof_files": saved_files,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "catboost": catboost.__version__,
            "lightgbm": lgb.__version__,
        },
        "elapsed_seconds": round(float(time.time() - t0), 3),
        "submitted": False,
    }

    with open(os.path.join(wd, "a004_output.json"), "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print("A004_OUTPUT_JSON=" + json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
