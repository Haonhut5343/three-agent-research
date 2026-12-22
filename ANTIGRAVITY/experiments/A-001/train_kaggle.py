"""A-001 Track 1 (Kaggle CPU, private, internet OFF): End-to-end pipeline smoke test.
Stage 1: Simple L2 LogisticRegression baseline (strict in-fold scaling + OHE).
Stage 2: Small low-parameter LightGBM (100 trees, num_leaves=15, max_depth=4).
CV split matches Muse P-001: StratifiedKFold(n_splits=5, shuffle=True, random_state=42).
No submission is performed.
"""
import gc
import glob
import json
import os
import platform
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def find_file(name: str) -> str:
    p = f"/kaggle/input/competitions/playground-series-s6e12/{name}"
    if os.path.exists(p):
        return p
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"Could not find {name} under /kaggle/input")
    return hits[0]


def main() -> None:
    t0 = time.time()
    train_path = find_file("train.csv")
    test_path = find_file("test.csv")
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    target_col, id_col = "attrition", "id"
    y = (train[target_col].astype(str).str.lower() == "yes").astype(int).to_numpy()
    feats = [c for c in train.columns if c not in (id_col, target_col)]
    cat_cols = [c for c in feats if train[c].dtype == object or str(train[c].dtype) == "bool"]
    num_cols = [c for c in feats if c not in cat_cols]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(train[feats], y))

    print(
        f"Loaded train={train.shape}, test={test.shape}, num={len(num_cols)}, cat={len(cat_cols)}, pos_rate={y.mean():.6f}",
        flush=True,
    )

    # --- Stage 1: Simple baseline (L2 LogisticRegression) ---
    t_lr = time.time()
    oof_lr = np.zeros(len(train), dtype=np.float64)
    test_lr = np.zeros(len(test), dtype=np.float64)
    lr_fold_auc = []
    lr_n_features = None
    lr_n_params = None

    X_lr_base = train[feats].copy()
    Xte_lr_base = test[feats].copy()
    for c in cat_cols:
        X_lr_base[c] = X_lr_base[c].astype(str)
        Xte_lr_base[c] = Xte_lr_base[c].astype(str)

    for fold_idx, (tr, va) in enumerate(folds):
        pre = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ],
            remainder="drop",
        )
        pipe = Pipeline(
            steps=[
                ("pre", pre),
                ("clf", LogisticRegression(C=1.0, max_iter=300, solver="lbfgs")),
            ]
        )
        pipe.fit(X_lr_base.iloc[tr], y[tr])
        p_va = pipe.predict_proba(X_lr_base.iloc[va])[:, 1]
        p_te = pipe.predict_proba(Xte_lr_base)[:, 1]
        oof_lr[va] = p_va
        test_lr += p_te / 5.0
        auc = float(roc_auc_score(y[va], p_va))
        lr_fold_auc.append(auc)
        if lr_n_params is None:
            clf = pipe.named_steps["clf"]
            lr_n_features = int(clf.coef_.shape[1])
            lr_n_params = int(clf.coef_.size + clf.intercept_.size)
        print(f"[Stage1 LogReg] fold={fold_idx} auc={auc:.6f} elapsed={time.time() - t0:.1f}s", flush=True)

    lr_oof_auc = float(roc_auc_score(y, oof_lr))
    lr_wall = float(time.time() - t_lr)
    del X_lr_base, Xte_lr_base
    gc.collect()

    # --- Stage 2: Small low-parameter LightGBM ---
    t_lgb = time.time()
    X_lgb = train[feats].copy()
    Xte_lgb = test[feats].copy()
    for c in cat_cols:
        cats_union = pd.Index(pd.concat([train[c].astype(str), test[c].astype(str)]).unique())
        X_lgb[c] = pd.Categorical(train[c].astype(str), categories=cats_union)
        Xte_lgb[c] = pd.Categorical(test[c].astype(str), categories=cats_union)
    for c in num_cols:
        X_lgb[c] = X_lgb[c].astype(np.float32)
        Xte_lgb[c] = Xte_lgb[c].astype(np.float32)

    oof_lgb = np.zeros(len(train), dtype=np.float64)
    test_lgb = np.zeros(len(test), dtype=np.float64)
    lgb_fold_auc = []

    lgb_params = dict(
        n_estimators=100,
        num_leaves=15,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    for fold_idx, (tr, va) in enumerate(folds):
        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(X_lgb.iloc[tr], y[tr])
        p_va = model.predict_proba(X_lgb.iloc[va])[:, 1]
        p_te = model.predict_proba(Xte_lgb)[:, 1]
        oof_lgb[va] = p_va
        test_lgb += p_te / 5.0
        auc = float(roc_auc_score(y[va], p_va))
        lgb_fold_auc.append(auc)
        print(f"[Stage2 SmallLGBM] fold={fold_idx} auc={auc:.6f} elapsed={time.time() - t0:.1f}s", flush=True)

    lgb_oof_auc = float(roc_auc_score(y, oof_lgb))
    lgb_wall = float(time.time() - t_lgb)

    # Simple 50/50 rank blend verification
    blend_oof = 0.5 * (rankdata(oof_lr) / len(oof_lr)) + 0.5 * (rankdata(oof_lgb) / len(oof_lgb))
    blend_test = 0.5 * (rankdata(test_lr) / len(test_lr)) + 0.5 * (rankdata(test_lgb) / len(test_lgb))
    blend_oof_auc = float(roc_auc_score(y, blend_oof))

    wd = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
    sub_path = os.path.join(wd, "a001_kaggle_test_pred.csv")
    pd.DataFrame({id_col: test[id_col], target_col: np.clip(blend_test, 0.0, 1.0)}).to_csv(sub_path, index=False)

    result = {
        "track": "kaggle_cpu",
        "experiment": "A-001",
        "status": "done",
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "n_num_cols": len(num_cols),
        "n_cat_cols": len(cat_cols),
        "positive_rate": float(y.mean()),
        "split": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "stage1_logreg": {
            "n_features": lr_n_features,
            "n_params": lr_n_params,
            "fold_auc": lr_fold_auc,
            "oof_auc": lr_oof_auc,
            "wall_sec": round(lr_wall, 3),
        },
        "stage2_lgbm_small": {
            "n_trees": 100,
            "max_leaves": 15,
            "max_depth": 4,
            "learning_rate": 0.1,
            "fold_auc": lgb_fold_auc,
            "oof_auc": lgb_oof_auc,
            "wall_sec": round(lgb_wall, 3),
        },
        "rank_blend_oof_auc": blend_oof_auc,
        "test_pred_rows": int(len(test)),
        "test_pred_file": "a001_kaggle_test_pred.csv",
        "test_pred_has_nan": bool(np.isnan(blend_test).any()),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "lightgbm": lgb.__version__,
        },
        "wall_sec": round(float(time.time() - t0), 3),
        "submitted": False,
    }

    out_path = os.path.join(wd, "a001_kaggle_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("A001_KAGGLE_RESULT_JSON=" + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
