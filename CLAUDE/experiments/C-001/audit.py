"""C-001 verification audit for S6E12 BRIEF claims. Runs on Kaggle CPU.
No training, no submission. Prints one JSON block between markers.
"""
import glob, json, os, platform, sys, time
import numpy as np
import pandas as pd

t0 = time.time()
def find(name):
    preferred = f"/kaggle/input/competitions/playground-series-s6e12/{name}"
    if os.path.exists(preferred):
        return preferred
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{name} not found under /kaggle/input; input listing: {sorted(glob.glob('/kaggle/input/**', recursive=True))[:50]}")
    return hits[0]

train_path, test_path = find("train.csv"), find("test.csv")
train = pd.read_csv(train_path)
test = pd.read_csv(test_path)
target, idc = "attrition", "id"
feats = [c for c in train.columns if c not in (idc, target)]
y = train[target].astype(str).str.lower().isin(["yes", "1", "true"]).astype(int)

staircase = {}
for c in feats:
    if pd.api.types.is_numeric_dtype(train[c]):
        vals = train[c].dropna()
        if vals.nunique() <= 200 and np.allclose(vals * 10, np.round(vals * 10)) and (vals % 1 != 0).any():
            staircase[c] = {
                "integer_share": round(float((train[c] % 1 == 0).mean()), 4),
                "nunique": int(vals.nunique()),
            }

audit = {
    "experiment": "C-001",
    "purpose": "verify BRIEF data claims; no training, no submission",
    "train_path": train_path, "test_path": test_path,
    "train_shape": list(train.shape), "test_shape": list(test.shape),
    "columns": list(train.columns),
    "test_columns_match_train_minus_target": list(test.columns) == [c for c in train.columns if c != target],
    "dtypes": {c: str(train[c].dtype) for c in train.columns},
    "target_values": {str(k): int(v) for k, v in train[target].value_counts(dropna=False).items()},
    "prevalence_yes": round(float(y.mean()), 6),
    "missing_train_total": int(train.isna().sum().sum()),
    "missing_test_total": int(test.isna().sum().sum()),
    "duplicate_id_train": int(train[idc].duplicated().sum()),
    "duplicate_id_test": int(test[idc].duplicated().sum()),
    "id_overlap_train_test": int(len(set(train[idc]) & set(test[idc]))),
    "nunique_train": {c: int(train[c].nunique()) for c in feats},
    "unseen_test_rows_by_feature": {
        c: int((~test[c].isin(set(train[c].dropna().unique()))).sum()) for c in feats
    },
    "staircase_one_decimal_columns": staircase,
    "environment": {"python": sys.version.split()[0], "pandas": pd.__version__,
                    "numpy": np.__version__, "platform": platform.platform()},
    "wall_sec": round(time.time() - t0, 1),
}
print("AUDIT_JSON_START")
print(json.dumps(audit, indent=2))
print("AUDIT_JSON_END")
with open("/kaggle/working/c001_audit.json" if os.path.isdir("/kaggle/working") else "c001_audit.json", "w") as f:
    json.dump(audit, f, indent=2)
