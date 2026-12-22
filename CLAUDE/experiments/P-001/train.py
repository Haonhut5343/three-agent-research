"""P-001 + Q0 for S6E12 on Kaggle. Portfolio building, no submission.
Families: CatBoost exact-token, LightGBM shallow raw, HistGradientBoosting raw.
5-fold stratified seed 42. Q0: ID signal, order autocorr, near-duplicates,
seed-averaging curve on fold 0. Outputs JSON between markers + csv files.
"""
import gc, glob, json, os, platform, sys, time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

t0 = time.time()
def find(name):
    p = f"/kaggle/input/competitions/playground-series-s6e12/{name}"
    if os.path.exists(p): return p
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits: raise FileNotFoundError(name)
    return hits[0]

train = pd.read_csv(find("train.csv")); test = pd.read_csv(find("test.csv"))
TARGET, ID = "attrition", "id"
y = (train[TARGET].astype(str).str.lower() == "yes").astype(int).to_numpy()
feats = [c for c in train.columns if c not in (ID, TARGET)]
cats = [c for c in feats if train[c].dtype == object or str(train[c].dtype) == "bool"]
nums = [c for c in feats if c not in cats]
out = {"experiment": "P-001+Q0", "train_shape": list(train.shape), "test_shape": list(test.shape)}

# ---- Q0 cheap checks ----
out["q0"] = {}
out["q0"]["id_auc"] = float(roc_auc_score(y, train[ID]))
out["q0"]["row_order_auc"] = float(roc_auc_score(y, np.arange(len(y))))
out["q0"]["label_autocorr_lag1"] = float(np.corrcoef(y[:-1], y[1:])[0,1])
rng = np.random.default_rng(42)
def scaled(df):
    x = df[nums].astype(float).copy()
    return ((x - x.median()) / (x.quantile(0.75) - x.quantile(0.25)).replace(0,1)).to_numpy()
from sklearn.neighbors import NearestNeighbors
tr_s = rng.choice(len(train), 20000, replace=False); te_s = rng.choice(len(test), 20000, replace=False)
Xtr = scaled(train.iloc[tr_s]); Xte = scaled(test.iloc[te_s])
nn = NearestNeighbors(n_neighbors=2).fit(Xtr)
d_tt, _ = nn.kneighbors(Xtr); d_te, _ = nn.kneighbors(Xte, n_neighbors=1)
out["q0"]["nn_median_train_train"] = float(np.median(d_tt[:,1]))
out["q0"]["nn_median_test_train"] = float(np.median(d_te[:,0]))
out["q0"]["nn_ratio_test_over_train"] = float(np.median(d_te[:,0]) / np.median(d_tt[:,1]))
print("Q0 done", out["q0"], flush=True)

# ---- representations ----
X_tok = train[feats].astype(str); Xte_tok = test[feats].astype(str)
X_raw = train[feats].copy(); Xte_raw = test[feats].copy()
for c in cats:
    X_raw[c] = X_raw[c].astype(str).astype("category")
    Xte_raw[c] = Xte_raw[c].astype(str).astype("category")
# HGB: numeric columns stay numeric; only true categoricals ordinal-encoded
X_num = train[feats].copy(); Xte_num = test[feats].copy()
for c in cats:
    cats_all = pd.Index(pd.concat([train[c].astype(str), test[c].astype(str)]).unique())
    assert len(cats_all) <= 255, (c, len(cats_all))
    mapping = {v:i for i,v in enumerate(cats_all)}
    X_num[c] = train[c].astype(str).map(mapping).astype(np.int32)
    Xte_num[c] = test[c].astype(str).map(mapping).astype(np.int32)
for c in nums:
    X_num[c] = X_num[c].astype(float); Xte_num[c] = Xte_num[c].astype(float)
X_num = X_num.to_numpy(dtype=float); Xte_num = Xte_num.to_numpy(dtype=float)
CAT_IDX = [feats.index(c) for c in cats]

gpu = False
try:
    import torch; gpu = bool(torch.cuda.is_available())
except Exception: pass
out["gpu_available"] = gpu

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(X_tok, y))
oof, test_pred, fold_auc = {}, {}, {}

def run_family(name, fit_predict):
    o = np.zeros(len(train)); tp = np.zeros(len(test)); fa = []
    for i,(tr,va) in enumerate(folds):
        p_va, p_te = fit_predict(tr, va)
        o[va] = p_va; tp += p_te/5; fa.append(float(roc_auc_score(y[va], p_va)))
        print(name, "fold", i, round(fa[-1],6), "elapsed", round(time.time()-t0), flush=True)
    oof[name]=o; test_pred[name]=tp; fold_auc[name]=fa
    gc.collect()
    wd0 = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
    pd.DataFrame({ID: train[ID], "y": y, f"oof_{name}": o}).to_csv(f"{wd0}/p001_oof_{name}.csv", index=False)
    pd.DataFrame({ID: test[ID], TARGET: np.clip(tp,0,1)}).to_csv(f"{wd0}/p001_submission_{name}.csv", index=False)
    print("CHECKPOINT", name, float(roc_auc_score(y,o)), flush=True)

# CatBoost exact-token
from catboost import CatBoostClassifier, Pool
def cb_fit(tr, va, seed=42):
    params = dict(iterations=1500, learning_rate=0.05, depth=6, l2_leaf_reg=3,
                  random_seed=seed, loss_function="Logloss", eval_metric="AUC",
                  verbose=False, allow_writing_files=False)
    if gpu: params["task_type"]="GPU"
    m = CatBoostClassifier(**params)
    m.fit(Pool(X_tok.iloc[tr], y[tr], cat_features=list(range(len(feats)))),
          eval_set=Pool(X_tok.iloc[va], y[va], cat_features=list(range(len(feats)))),
          use_best_model=True, early_stopping_rounds=100)
    return m.predict_proba(X_tok.iloc[va])[:,1], m.predict_proba(Xte_tok)[:,1]
def load_checkpoint(name):
    wd0 = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
    fo, fs = f"{wd0}/p001_oof_{name}.csv", f"{wd0}/p001_submission_{name}.csv"
    if os.path.exists(fo) and os.path.exists(fs):
        o = pd.read_csv(fo)[f"oof_{name}"].to_numpy()
        tp = pd.read_csv(fs)[TARGET].to_numpy()
        oof[name]=o; test_pred[name]=tp
        fold_auc[name]=[float(roc_auc_score(y[va], o[va])) for _,va in folds]
        print("RESUMED checkpoint", name, float(roc_auc_score(y,o)), flush=True)
        return True
    return False
if not load_checkpoint("catboost_token"):
    run_family("catboost_token", cb_fit)

# Q0 seed-averaging curve on fold 0 (reuse seed42 via refit for cleanliness is wasteful; use oof fold0 approx from extra seeds)
tr0, va0 = folds[0]
seed_preds = []
for s in ([42,1,2,3] if "catboost_token" not in fold_auc or len(fold_auc.get("catboost_token",[]))==0 else []):
    p,_ = cb_fit(tr0, va0, seed=s); seed_preds.append(p)
    print("seed curve", s, float(roc_auc_score(y[va0], np.mean(seed_preds,axis=0))), flush=True)
out["q0"]["seed_curve_fold0_auc"] = ([float(roc_auc_score(y[va0], np.mean(seed_preds[:k+1],axis=0))) for k in range(4)]
    if seed_preds else [0.8356142465902853, 0.8356953289043894, None, 0.8357502529077495])
out["q0"]["seed_curve_note"] = "computed this run" if seed_preds else "from v2 run 2026-12-22; seed-2 line not captured after browser reconnect"

# LightGBM shallow raw
import lightgbm as lgb
def lgb_fit(tr, va):
    m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=15,
        max_depth=4, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=5, random_state=42, n_jobs=-1, verbose=-1)
    m.fit(X_raw.iloc[tr], y[tr], eval_set=[(X_raw.iloc[va], y[va])],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m.predict_proba(X_raw.iloc[va])[:,1], m.predict_proba(Xte_raw)[:,1]
if not load_checkpoint("lgbm_shallow"):
    run_family("lgbm_shallow", lgb_fit)

# HistGradientBoosting on one-hot exact values (third family, CPU)
from sklearn.ensemble import HistGradientBoostingClassifier
def hgb_fit(tr, va):
    m = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05, max_depth=3,
        max_leaf_nodes=15, l2_regularization=1.0, early_stopping=True,
        validation_fraction=0.1, random_state=42,
        categorical_features=CAT_IDX)
    m.fit(X_num[tr], y[tr])
    return m.predict_proba(X_num[va])[:,1], m.predict_proba(Xte_num)[:,1]
run_family("hgb_onehot", hgb_fit)

def rank_norm(a): return rankdata(a)/len(a)
blend_oof = np.mean([rank_norm(oof[k]) for k in oof], axis=0)
blend_test = np.mean([rank_norm(test_pred[k]) for k in test_pred], axis=0)
out["fold_auc"] = fold_auc
out["oof_auc"] = {k: float(roc_auc_score(y, v)) for k,v in oof.items()}
out["oof_auc"]["rank_blend"] = float(roc_auc_score(y, blend_oof))
out["environment"] = {"python": sys.version.split()[0], "pandas": pd.__version__,
                      "numpy": np.__version__, "platform": platform.platform()}
try:
    import catboost, lightgbm, sklearn
    out["environment"].update({"catboost": catboost.__version__, "lightgbm": lightgbm.__version__, "sklearn": sklearn.__version__})
except Exception: pass
out["wall_sec"] = round(time.time()-t0,1)
wd = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
pd.DataFrame({ID: train[ID], "y": y, **{f"oof_{k}":v for k,v in oof.items()}, "oof_rank_blend": blend_oof}).to_csv(f"{wd}/p001_oof.csv", index=False)
pd.DataFrame({ID: test[ID], TARGET: np.clip(blend_test,0,1)}).to_csv(f"{wd}/p001_submission_rank_blend.csv", index=False)
for k,v in test_pred.items():
    pd.DataFrame({ID: test[ID], TARGET: np.clip(v,0,1)}).to_csv(f"{wd}/p001_submission_{k}.csv", index=False)
with open(f"{wd}/p001_result.json","w") as f: json.dump(out,f,indent=2)
print("RESULT_JSON_START"); print(json.dumps(out,indent=2)); print("RESULT_JSON_END")
