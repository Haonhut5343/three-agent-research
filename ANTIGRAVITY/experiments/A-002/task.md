# A-002 — Neural tabular family `N` (`TabM-PLR` locked)

- Status: **Approved by owner ("dùng colab", 2026-12-23 UTC).** Executing with strict safety cap: 25-minute hard timeout, automatic `colab stop` in `trap`, target `L4` GPU (fallback `T4`).
- Objective: Train one seed (`MODEL_SEED=1001`) of locked **`TabM-PLR`** across all 5 canonical folds (`scikit-learn==1.6.1`, `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) on Google Colab (exclusive to Antigravity). Save private OOF (`id,fold,y,p_yes`) matching `A-004` `split_digest` for `A-005.base`.
- Locked configuration:
  - Libraries: `tabm==0.0.3`, `rtdl-num-embeddings==0.0.12`.
  - Numerical preprocessing (20 cols): `QuantileTransformer(output_distribution="normal", n_quantiles=1000, subsample=100000, random_state=1001+fold)` fit strictly on inner training fold `itr`, clipped to `[-5, 5]`, `float32`.
  - Categorical preprocessing (7 cols): string vocabulary fit strictly on `itr`, unknown levels mapped to reserved index `n_seen` (`"__UNK__"`).
  - Model: `PeriodicEmbeddings(20, d_embedding=16, lite=False)` + `TabM.make(k=32, n_blocks=3, d_block=512, dropout=0.1, d_out=1)`.
  - Loss: mean `BCEWithLogitsLoss` independently across all `k=32` predictions (NOT loss of mean).
  - Inference: average `k=32` **probabilities** (`sigmoid(logits).mean(dim=1)`), NOT logits.
  - Optimization: `AdamW(lr=2e-3, weight_decay=3e-4)`, `CosineAnnealingLR(T_max=25)`, `batch_size=2048`, max `25` epochs, patience `5` on inner `iva` ROC-AUC (`StratifiedShuffleSplit` 90/10 inside outer `tr`, seed `2000+fold`), deterministic per-epoch batch shuffling (`seed=1001+fold*100+epoch`).
  - Fallback (only if `tabm` fails compatibility check): `RealMLP` (`pytabkit==1.8.0`).
- Safety: automatic `colab stop` in `trap`, hard 25-minute execution timeout, zero submissions (`submission_approved = false`).
