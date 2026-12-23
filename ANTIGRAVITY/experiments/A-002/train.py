"""A-002 — Locked TabM-PLR neural family N on Google Colab GPU (1 seed, 5 canonical folds).

Strict leakage control:
  - Canonical CV: sklearn==1.6.1 StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    on original train.csv order (Yes=1, No=0).
  - Inner 90/10 StratifiedShuffleSplit(random_state=2000+fold) inside outer train fold tr
    for QuantileTransformer fitting, categorical vocabulary fitting, and early stopping.
  - Outer validation fold va is NEVER seen during preprocessing or stopping.
  - Model seed (1001) independent of split seed (42).
  - Deterministic minibatch order per epoch so A-003.mc can match training identically.

CRITICAL TabM conventions:
  - Train by minimizing mean BCEWithLogitsLoss over all k=32 sub-predictions independently.
  - Infer by averaging k=32 predicted probabilities (sigmoid), NOT logits.

No submission is performed.
"""
import copy
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from rtdl_num_embeddings import PeriodicEmbeddings
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import QuantileTransformer
from tabm import TabM

MODEL_SEED = 1001
BATCH_SIZE = 2048
MAX_EPOCHS = 25
PATIENCE = 5
LR = 2e-3
WEIGHT_DECAY = 3e-4
K_SUBMODELS = 32
N_BLOCKS = 3
D_BLOCK = 512
DROPOUT = 0.1
D_EMBEDDING = 16


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def predict_probs(model, x_num_t, x_cat_t, device, amp_dtype, batch_size=8192):
    model.eval()
    n = x_num_t.shape[0]
    preds = np.empty(n, dtype=np.float64)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xn = x_num_t[start:end].to(device, non_blocking=True)
            xc = x_cat_t[start:end].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(xn, xc).squeeze(-1)  # (B, k)
            probs = torch.sigmoid(logits.float()).mean(dim=1)  # average probabilities
            preds[start:end] = probs.cpu().numpy()
    return preds


def main() -> None:
    t0 = time.time()
    set_seed(MODEL_SEED)
    assert sklearn.__version__ == "1.6.1", f"Expected sklearn==1.6.1, got {sklearn.__version__}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Expected CUDA GPU on Colab runtime"
    gpu_name = torch.cuda.get_device_name(0)
    use_bf16 = bool(torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Device={gpu_name} torch={torch.__version__} cuda={torch.version.cuda} amp={amp_dtype}", flush=True)

    train_path = "/content/train.csv.gz"
    test_path = "/content/test.csv.gz"
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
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
    print(f"Loaded train={train.shape}, test={test.shape}, num={len(num_cols)}, cat={len(cat_cols)}", flush=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(len(train)), y))
    fold_arr = np.full(len(train), -1, dtype=np.int64)
    for f, (_, va) in enumerate(folds):
        fold_arr[va] = f
    split_digest = compute_split_digest(ids_tr, fold_arr, y)
    print(f"Split digest: {split_digest}", flush=True)

    X_num_raw = train[num_cols].to_numpy(dtype=np.float32)
    Xte_num_raw = test[num_cols].to_numpy(dtype=np.float32)
    cat_tr_strs = [train[c].astype(str).to_numpy() for c in cat_cols]
    cat_te_strs = [test[c].astype(str).to_numpy() for c in cat_cols]

    oof = np.zeros(len(train), dtype=np.float64)
    test_pred = np.zeros(len(test), dtype=np.float64)
    fold_auc = []
    best_epochs = []
    fold_walls = []
    peak_vrams = []
    n_params = None

    criterion = nn.BCEWithLogitsLoss()

    for f, (tr, va) in enumerate(folds):
        tf = time.time()
        set_seed(MODEL_SEED + f)
        torch.cuda.reset_peak_memory_stats()

        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=2000 + f)
        itr_rel, iva_rel = next(sss.split(np.zeros(len(tr)), y[tr]))
        itr = tr[itr_rel]
        iva = tr[iva_rel]

        # Numeric preprocessing strictly fit on itr
        qt = QuantileTransformer(
            output_distribution="normal",
            n_quantiles=1000,
            subsample=100000,
            random_state=MODEL_SEED + f,
        )
        xn_itr = np.clip(qt.fit_transform(X_num_raw[itr]), -5.0, 5.0).astype(np.float32)
        xn_iva = np.clip(qt.transform(X_num_raw[iva]), -5.0, 5.0).astype(np.float32)
        xn_va = np.clip(qt.transform(X_num_raw[va]), -5.0, 5.0).astype(np.float32)
        xn_te = np.clip(qt.transform(Xte_num_raw), -5.0, 5.0).astype(np.float32)

        # Categorical vocabularies strictly fit on itr; reserve index n_seen for "__UNK__"
        xc_itr = np.empty((len(itr), len(cat_cols)), dtype=np.int64)
        xc_iva = np.empty((len(iva), len(cat_cols)), dtype=np.int64)
        xc_va = np.empty((len(va), len(cat_cols)), dtype=np.int64)
        xc_te = np.empty((len(test), len(cat_cols)), dtype=np.int64)
        cardinalities = []
        for j in range(len(cat_cols)):
            uniq = pd.Index(pd.unique(cat_tr_strs[j][itr]))
            unk_id = len(uniq)
            cardinalities.append(unk_id + 1)
            mapping = {v: i for i, v in enumerate(uniq)}
            xc_itr[:, j] = [mapping.get(v, unk_id) for v in cat_tr_strs[j][itr]]
            xc_iva[:, j] = [mapping.get(v, unk_id) for v in cat_tr_strs[j][iva]]
            xc_va[:, j] = [mapping.get(v, unk_id) for v in cat_tr_strs[j][va]]
            xc_te[:, j] = [mapping.get(v, unk_id) for v in cat_te_strs[j]]

        # Move fold tensors to GPU for maximum throughput (dataset is small: ~50 MB!)
        xn_itr_t = torch.from_numpy(xn_itr).to(device)
        xc_itr_t = torch.from_numpy(xc_itr).to(device)
        y_itr_t = torch.from_numpy(y[itr].astype(np.float32)).to(device)
        xn_iva_t = torch.from_numpy(xn_iva)
        xc_iva_t = torch.from_numpy(xc_iva)
        xn_va_t = torch.from_numpy(xn_va)
        xc_va_t = torch.from_numpy(xc_va)
        xn_te_t = torch.from_numpy(xn_te)
        xc_te_t = torch.from_numpy(xc_te)

        num_emb = PeriodicEmbeddings(len(num_cols), d_embedding=D_EMBEDDING, lite=False)
        model = TabM.make(
            n_num_features=len(num_cols),
            cat_cardinalities=cardinalities,
            num_embeddings=num_emb,
            d_out=1,
            k=K_SUBMODELS,
            n_blocks=N_BLOCKS,
            d_block=D_BLOCK,
            dropout=DROPOUT,
        ).to(device)

        if n_params is None:
            n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
            print(f"TabM-PLR trainable params: {n_params}", flush=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
        scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))

        best_iva_auc = -1.0
        best_epoch = -1
        best_state = None
        no_improve = 0
        n_itr = xn_itr_t.shape[0]
        y_iva = y[iva]

        for epoch in range(MAX_EPOCHS):
            model.train()
            gen = torch.Generator(device="cpu").manual_seed(MODEL_SEED + f * 100 + epoch)
            perm = torch.randperm(n_itr, generator=gen).to(device)
            for start in range(0, n_itr, BATCH_SIZE):
                idx = perm[start : start + BATCH_SIZE]
                xb_n = xn_itr_t[idx]
                xb_c = xc_itr_t[idx]
                yb = y_itr_t[idx]
                yb_k = yb.unsqueeze(1).expand(-1, K_SUBMODELS)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(xb_n, xb_c).squeeze(-1)  # (B, k)
                    loss = criterion(logits, yb_k)
                if use_bf16:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                else:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
            scheduler.step()

            p_iva = predict_probs(model, xn_iva_t, xc_iva_t, device, amp_dtype)
            iva_auc = float(roc_auc_score(y_iva, p_iva))
            if iva_auc > best_iva_auc:
                best_iva_auc = iva_auc
                best_epoch = epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            print(
                f"[TabM-PLR] f={f} ep={epoch+1:02d} iva_auc={iva_auc:.6f} best={best_iva_auc:.6f} "
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )
            if no_improve >= PATIENCE:
                break

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        p_va = predict_probs(model, xn_va_t, xc_va_t, device, amp_dtype)
        p_te = predict_probs(model, xn_te_t, xc_te_t, device, amp_dtype)
        oof[va] = p_va
        test_pred += p_te / 5.0

        va_auc = float(roc_auc_score(y[va], p_va))
        ft = float(time.time() - tf)
        vram_mb = float(torch.cuda.max_memory_allocated()) / 1e6
        fold_auc.append(va_auc)
        best_epochs.append(best_epoch)
        fold_walls.append(round(ft, 3))
        peak_vrams.append(round(vram_mb, 1))
        print(
            f"[TabM-PLR DONE] fold={f} va_auc={va_auc:.6f} best_ep={best_epoch} "
            f"wall={ft:.1f}s vram={vram_mb:.1f}MB",
            flush=True,
        )

        del model, best_state, optimizer, scheduler, scaler
        del xn_itr_t, xc_itr_t, y_itr_t, xn_iva_t, xc_iva_t, xn_va_t, xc_va_t, xn_te_t, xc_te_t
        torch.cuda.empty_cache()
        gc.collect()

    assert np.all(np.isfinite(oof)) and np.all((oof >= 0.0) & (oof <= 1.0))
    assert np.all(np.isfinite(test_pred))
    oof_auc = float(roc_auc_score(y, oof))

    oof_path = "/content/a002_oof_tabm_plr.csv"
    test_path_out = "/content/a002_test_tabm_plr.csv"
    pd.DataFrame({"id": ids_tr, "fold": fold_arr, "y": y, "p_yes": oof}).to_csv(oof_path, index=False)
    pd.DataFrame({"id": ids_te, "attrition": np.clip(test_pred, 0.0, 1.0)}).to_csv(test_path_out, index=False)

    env = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_name": gpu_name,
        "amp_dtype": str(amp_dtype),
        "tabm": importlib.metadata.version("tabm"),
        "rtdl_num_embeddings": importlib.metadata.version("rtdl-num-embeddings"),
    }

    output = {
        "stage": "A-002",
        "architecture": "TabM-PLR",
        "split_digest": split_digest,
        "model_seed": MODEL_SEED,
        "n_trainable_params": n_params,
        "locked_config": {
            "k": K_SUBMODELS,
            "n_blocks": N_BLOCKS,
            "d_block": D_BLOCK,
            "dropout": DROPOUT,
            "d_embedding": D_EMBEDDING,
            "num_embeddings": "PeriodicEmbeddings(lite=False)",
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "scheduler": "CosineAnnealingLR(T_max=25)",
            "scaler": "QuantileTransformer(normal, n_quantiles=1000, subsample=100000) clipped [-5,5]",
        },
        "oof_auc": oof_auc,
        "fold_auc": fold_auc,
        "best_epochs": best_epochs,
        "per_fold_wall_sec": fold_walls,
        "peak_vram_mb": peak_vrams,
        "oof_file": "a002_oof_tabm_plr.csv",
        "oof_sha256": file_sha256(oof_path),
        "test_file": "a002_test_tabm_plr.csv",
        "test_sha256": file_sha256(test_path_out),
        "environment": env,
        "elapsed_seconds": round(float(time.time() - t0), 3),
        "submitted": False,
    }
    with open("/content/a002_output.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print("A002_OUTPUT_JSON=" + json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
