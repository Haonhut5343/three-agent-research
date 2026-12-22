"""A-001 Track 2 (Colab GPU T4): End-to-end GPU pipeline smoke test.
Small low-parameter PyTorch MLP (input_dim -> 32 -> 16 -> 1) on 50k stratified sample.
Strict in-fold preprocessing (StandardScaler + OneHotEncoder). 5-fold CV seed 42.
No submission is performed.
"""
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    t0 = time.time()
    set_seed(42)

    data_path = "/content/s6e12_train_50k.csv.gz"
    df = pd.read_csv(data_path)
    target_col, id_col = "attrition", "id"
    y = (df[target_col].astype(str).str.lower() == "yes").astype(np.float32).to_numpy()
    feats = [c for c in df.columns if c not in (id_col, target_col)]
    cat_cols = [c for c in feats if df[c].dtype == object or str(df[c].dtype) == "bool"]
    num_cols = [c for c in feats if c not in cat_cols]

    X_df = df[feats].copy()
    for c in cat_cols:
        X_df[c] = X_df[c].astype(str)

    gpu_available = bool(torch.cuda.is_available())
    device = torch.device("cuda" if gpu_available else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if gpu_available else None

    print(
        f"Loaded sample={df.shape}, pos_rate={y.mean():.6f}, device={device}, gpu_name={gpu_name}",
        flush=True,
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(df), dtype=np.float64)
    fold_auc = []
    n_input_features = None
    n_trainable_params = None

    batch_size = 512
    epochs = 6

    for fold_idx, (tr, va) in enumerate(skf.split(X_df, y.astype(int))):
        set_seed(42 + fold_idx)
        pre = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ],
            remainder="drop",
        )
        X_tr = pre.fit_transform(X_df.iloc[tr]).astype(np.float32)
        X_va = pre.transform(X_df.iloc[va]).astype(np.float32)
        y_tr = y[tr]
        y_va = y[va]

        in_dim = int(X_tr.shape[1])
        model = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        ).to(device)

        if n_trainable_params is None:
            n_input_features = in_dim
            n_trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

        ds_tr = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
        dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        criterion = nn.BCEWithLogitsLoss()

        model.train()
        for _ in range(epochs):
            for xb, yb in dl_tr:
                xb = xb.to(device)
                yb = yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(xb).squeeze(-1)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            va_tensor = torch.from_numpy(X_va).to(device)
            probs = torch.sigmoid(model(va_tensor).squeeze(-1)).cpu().numpy()

        oof[va] = probs
        auc = float(roc_auc_score(y_va, probs))
        fold_auc.append(auc)
        print(
            f"[Colab TinyMLP] fold={fold_idx} auc={auc:.6f} params={n_trainable_params} elapsed={time.time() - t0:.1f}s",
            flush=True,
        )

    oof_auc = float(roc_auc_score(y, oof))
    result = {
        "track": "colab_gpu_t4",
        "experiment": "A-001",
        "status": "done",
        "gpu_available": gpu_available,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "sample_shape": list(df.shape),
        "positive_rate": float(y.mean()),
        "split": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42) on 50k stratified sample",
        "architecture": "Linear(d,32)-ReLU-Linear(32,16)-ReLU-Linear(16,1)",
        "epochs": epochs,
        "batch_size": batch_size,
        "n_input_features": n_input_features,
        "n_trainable_params": n_trainable_params,
        "fold_auc": fold_auc,
        "oof_auc": oof_auc,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
        },
        "wall_sec": round(float(time.time() - t0), 3),
        "submitted": False,
    }

    out_path = "/content/a001_colab_result.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("A001_COLAB_RESULT_JSON=" + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
