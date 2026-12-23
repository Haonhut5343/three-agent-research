"""X-03: TabM that starts from the cross-fitted additive logit, so it learns only the correction.

Derived from ANTIGRAVITY/experiments/A-002/train.py. Same split, preprocessing, network, seed and schedule.
Changes: a fixed per-row offset is added in float32 to all 32 sub-predictions (training, early stopping,
scoring, test), and the output layer starts at zero.
Inputs in /content: train.csv.gz, test.csv.gz, x03_offsets_fold_{0..4}.npz (EXEC/X-03/offsets.py).
X03_MODE = fold0..fold4 | assemble | all. X03_OFFSET = glm (default) | zero (control, fold0 only).
No submission.
"""
import argparse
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


def predict_probs(model, x_num_t, x_cat_t, device, amp_dtype, off, batch_size=8192):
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
            o = torch.from_numpy(off[start:end]).to(device).unsqueeze(1)
            probs = torch.sigmoid(logits.float() + o).mean(dim=1)  # average probabilities
            preds[start:end] = probs.cpu().numpy()
    return preds


def get_env_info(gpu_name: str, amp_dtype) -> dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_name": gpu_name,
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "amp_dtype": str(amp_dtype),
        "tabm": importlib.metadata.version("tabm"),
        "rtdl_num_embeddings": importlib.metadata.version("rtdl-num-embeddings"),
    }


def run_one_fold(
    f: int,
    tr: np.ndarray,
    va: np.ndarray,
    y: np.ndarray,
    X_num_raw: np.ndarray,
    Xte_num_raw: np.ndarray,
    cat_tr_strs: list,
    cat_te_strs: list,
    num_cols: list,
    cat_cols: list,
    device: torch.device,
    use_bf16: bool,
    amp_dtype,
    split_digest: str,
    env: dict,
    out_dir: str,
    zero_offset: bool,
) -> dict:
    tf = time.time()
    set_seed(MODEL_SEED + f)
    torch.cuda.reset_peak_memory_stats()

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=2000 + f)
    itr_rel, iva_rel = next(sss.split(np.zeros(len(tr)), y[tr]))
    itr = tr[itr_rel]
    iva = tr[iva_rel]

    z = np.load(os.path.join(out_dir, f"x03_offsets_fold_{f}.npz"))
    assert str(z["split_digest"].item()) == split_digest, "offsets come from another split"
    for k, idx in (("itr", itr), ("iva", iva), ("va", va)):
        assert np.array_equal(z[k], idx), f"offset rows differ: {k}"
    off = {k: np.asarray(z[k], dtype=np.float32) for k in ("off_itr", "off_iva", "off_va", "off_te")}
    assert len(off["off_te"]) == len(Xte_num_raw) and all(np.isfinite(v).all() for v in off.values())
    offset_auc = float(roc_auc_score(y[va], off["off_va"]))
    if zero_offset:
        off = {k: np.zeros_like(v) for k, v in off.items()}
    off_itr_t = torch.from_numpy(off["off_itr"]).to(device)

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
    xc_te = np.empty((Xte_num_raw.shape[0], len(cat_cols)), dtype=np.int64)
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
    with torch.no_grad():
        for p in model.output.parameters():
            p.zero_()

    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    print(f"[TabM-PLR] fold={f} trainable_params={n_params} amp={amp_dtype}", flush=True)

    criterion = nn.BCEWithLogitsLoss()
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
        te = time.time()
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
            loss = criterion(logits.float() + off_itr_t[idx].unsqueeze(1), yb_k)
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

        p_iva = predict_probs(model, xn_iva_t, xc_iva_t, device, amp_dtype, off["off_iva"])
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
            f"ep_sec={time.time()-te:.1f}s elapsed={time.time()-tf:.1f}s",
            flush=True,
        )
        if no_improve >= PATIENCE:
            break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    p_va = predict_probs(model, xn_va_t, xc_va_t, device, amp_dtype, off["off_va"])
    p_te = predict_probs(model, xn_te_t, xc_te_t, device, amp_dtype, off["off_te"])
    assert np.all(np.isfinite(p_va)) and np.all((p_va >= 0.0) & (p_va <= 1.0))
    assert np.all(np.isfinite(p_te))

    va_auc = float(roc_auc_score(y[va], p_va))
    ft = float(time.time() - tf)
    vram_mb = float(torch.cuda.max_memory_allocated()) / 1e6

    tag = "x03zero" if zero_offset else "x03"
    np.savez_compressed(
        os.path.join(out_dir, f"{tag}_fold_{f}.npz"),
        va_idx=va.astype(np.int64),
        p_va=p_va.astype(np.float64),
        p_te=p_te.astype(np.float64),
    )
    meta = {
        "fold": int(f),
        "split_digest": split_digest,
        "va_auc": va_auc,
        "offset_only_auc": offset_auc,
        "zero_offset": zero_offset,
        "best_iva_auc": best_iva_auc,
        "best_epoch": int(best_epoch),
        "wall_sec": round(ft, 3),
        "vram_mb": round(vram_mb, 1),
        "n_params": n_params,
        "environment": env,
    }
    with open(os.path.join(out_dir, f"{tag}_fold_{f}.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    print(
        f"[TabM-PLR DONE] fold={f} va_auc={va_auc:.6f} best_ep={best_epoch} "
        f"wall={ft:.1f}s vram={vram_mb:.1f}MB",
        flush=True,
    )

    del model, best_state, optimizer, scheduler, scaler
    del xn_itr_t, xc_itr_t, y_itr_t, xn_iva_t, xc_iva_t, xn_va_t, xc_va_t, xn_te_t, xc_te_t
    torch.cuda.empty_cache()
    gc.collect()
    return meta


def assemble_folds(
    ids_tr: np.ndarray,
    ids_te: np.ndarray,
    fold_arr: np.ndarray,
    y: np.ndarray,
    split_digest: str,
    out_dir: str,
    t0: float,
) -> dict:
    n_tr = len(ids_tr)
    n_te = len(ids_te)
    oof = np.full(n_tr, np.nan, dtype=np.float64)
    test_pred = np.zeros(n_te, dtype=np.float64)
    fold_auc, best_epochs, fold_walls, peak_vrams = [], [], [], []
    n_params = None
    env = None

    for f in range(5):
        npz_path = os.path.join(out_dir, f"x03_fold_{f}.npz")
        meta_path = os.path.join(out_dir, f"x03_fold_{f}.json")
        assert os.path.exists(npz_path) and os.path.exists(meta_path), f"Missing fold {f} checkpoint!"
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        assert meta["split_digest"] == split_digest, f"Split digest mismatch on fold {f}!"
        data = np.load(npz_path)
        va_idx = data["va_idx"]
        assert np.all(fold_arr[va_idx] == f), f"Fold index mismatch on fold {f}!"
        oof[va_idx] = data["p_va"]
        test_pred += data["p_te"] / 5.0
        fold_auc.append(float(meta["va_auc"]))
        best_epochs.append(int(meta["best_epoch"]))
        fold_walls.append(float(meta["wall_sec"]))
        peak_vrams.append(float(meta["vram_mb"]))
        n_params = int(meta["n_params"])
        env = meta["environment"]

    assert np.all(np.isfinite(oof)) and np.all((oof >= 0.0) & (oof <= 1.0))
    assert np.all(np.isfinite(test_pred))
    oof_auc = float(roc_auc_score(y, oof))

    oof_path = os.path.join(out_dir, "x03_oof.csv")
    test_path_out = os.path.join(out_dir, "x03_test.csv")
    pd.DataFrame({"id": ids_tr, "fold": fold_arr, "y": y, "p_yes": oof}).to_csv(oof_path, index=False)
    pd.DataFrame({"id": ids_te, "attrition": np.clip(test_pred, 0.0, 1.0)}).to_csv(test_path_out, index=False)

    output = {
        "stage": "X-03",
        "architecture": "TabM-PLR + additive offset, zero-initialised output",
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
        "sum_fold_wall_sec": round(float(sum(fold_walls)), 3),
        "peak_vram_mb": peak_vrams,
        "oof_file": "x03_oof.csv",
        "oof_sha256": file_sha256(oof_path),
        "test_file": "x03_test.csv",
        "test_sha256": file_sha256(test_path_out),
        "environment": env,
        "elapsed_seconds": round(float(time.time() - t0), 3),
        "submitted": False,
    }
    with open(os.path.join(out_dir, "x03_output.json"), "w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2)
    print("X03_OUTPUT_JSON=" + json.dumps(output), flush=True)
    return output


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--assemble", action="store_true")
    args, _ = parser.parse_known_args()

    mode = os.environ.get("X03_MODE", "").strip().lower()
    if args.assemble:
        mode = "assemble"
    elif args.fold is not None:
        mode = f"fold{args.fold}"
    if not mode:
        mode = "all"

    assert sklearn.__version__ == "1.6.1", f"Expected sklearn==1.6.1, got {sklearn.__version__}"
    out_dir = "/content" if os.path.isdir("/content") else "."
    train = pd.read_csv(os.path.join(out_dir, "train.csv.gz"))
    test = pd.read_csv(os.path.join(out_dir, "test.csv.gz"))
    assert train.shape == (699689, 29), f"Unexpected train shape: {train.shape}"
    assert test.shape == (299867, 28), f"Unexpected test shape: {test.shape}"

    target_col, id_col = "attrition", "id"
    ids_tr = train[id_col].to_numpy(dtype=np.int64)
    ids_te = test[id_col].to_numpy(dtype=np.int64)
    y = (train[target_col].astype(str).str.lower() == "yes").astype(np.int64).to_numpy()
    assert int(y.sum()) == 124487

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(len(train)), y))
    fold_arr = np.full(len(train), -1, dtype=np.int64)
    for f, (_, va) in enumerate(folds):
        fold_arr[va] = f
    split_digest = compute_split_digest(ids_tr, fold_arr, y)
    print(f"X03_MODE={mode} | Split digest={split_digest}", flush=True)

    if mode == "assemble":
        assemble_folds(ids_tr, ids_te, fold_arr, y, split_digest, out_dir, t0)
        return

    zero = os.environ.get("X03_OFFSET", "glm") == "zero"
    assert not (zero and mode != "fold0"), "the zero-offset control is fold 0 only"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Expected CUDA GPU on Colab runtime"
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    use_bf16 = bool(cc[0] >= 8)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    env = get_env_info(gpu_name, amp_dtype)
    print(f"Device={gpu_name} cc={cc} torch={torch.__version__} cuda={torch.version.cuda} amp={amp_dtype}", flush=True)

    feats = [c for c in train.columns if c not in (id_col, target_col)]
    cat_cols = [c for c in feats if train[c].dtype == object or str(train[c].dtype) == "bool"]
    num_cols = [c for c in feats if c not in cat_cols]
    X_num_raw = train[num_cols].to_numpy(dtype=np.float32)
    Xte_num_raw = test[num_cols].to_numpy(dtype=np.float32)
    cat_tr_strs = [train[c].astype(str).to_numpy() for c in cat_cols]
    cat_te_strs = [test[c].astype(str).to_numpy() for c in cat_cols]

    if mode.startswith("fold"):
        f_idx = int(mode.replace("fold", ""))
        assert 0 <= f_idx < 5
        tr, va = folds[f_idx]
        run_one_fold(
            f_idx, tr, va, y, X_num_raw, Xte_num_raw, cat_tr_strs, cat_te_strs,
            num_cols, cat_cols, device, use_bf16, amp_dtype, split_digest, env, out_dir, zero
        )
        return

    for f_idx, (tr, va) in enumerate(folds):
        run_one_fold(
            f_idx, tr, va, y, X_num_raw, Xte_num_raw, cat_tr_strs, cat_te_strs,
            num_cols, cat_cols, device, use_bf16, amp_dtype, split_digest, env, out_dir, zero
        )
    assemble_folds(ids_tr, ids_te, fold_arr, y, split_digest, out_dir, t0)


if __name__ == "__main__":
    main()
