"""A-005.base — Local OOF validation and paired evaluation of E(N) against tree baseline B.

Runs locally on CPU (0 Colab CU). Strictly validates ID, fold, label, probability range,
and SHA-256 split_digest before blending.
"""
import argparse
import csv
import hashlib
import json
import os
import time

import numpy as np
from scipy.stats import rankdata


def load_oof(path: str):
    ids, folds, ys, ps = [], [], [], []
    with open(path, "r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        assert header == ["id", "fold", "y", "p_yes"], f"Bad header in {path}: {header}"
        for row in r:
            ids.append(int(row[0]))
            folds.append(int(row[1]))
            ys.append(int(row[2]))
            ps.append(float(row[3]))
    ids = np.asarray(ids, dtype=np.int64)
    folds = np.asarray(folds, dtype=np.int64)
    ys = np.asarray(ys, dtype=np.int64)
    ps = np.asarray(ps, dtype=np.float64)
    assert len(ids) == 699689, f"Expected 699689 rows in {path}, got {len(ids)}"
    assert np.all(np.isfinite(ps)) and np.all((ps >= 0.0) & (ps <= 1.0)), f"Bad probs in {path}"
    order = np.argsort(ids, kind="mergesort")
    ids, folds, ys, ps = ids[order], folds[order], ys[order], ps[order]
    assert len(np.unique(ids)) == 699689, f"Duplicate IDs in {path}"
    return ids, folds, ys, ps


def compute_split_digest(ids: np.ndarray, folds: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha256()
    for i in range(len(ids)):
        h.update(f"{int(ids[i])},{int(folds[i])},{int(y[i])}\n".encode("utf-8"))
    return h.hexdigest()


def rank_norm(a: np.ndarray) -> np.ndarray:
    return rankdata(a, method="average") / float(len(a))


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    r = rankdata(s, method="average")
    pos = y == 1
    n1 = float(pos.sum())
    n0 = float(len(y) - pos.sum())
    return float((r[pos].sum() - n1 * (n1 + 1.0) * 0.5) / (n1 * n0))


def classify_gate(delta: float, lower95: float, upper95: float, pos_folds: int) -> str:
    if delta >= 0.0001 and lower95 > 0.0 and pos_folds >= 4:
        return "pass"
    if upper95 < 0.0001:
        return "reject_target"
    return "inconclusive"


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--a004-dir", required=True)
    ap.add_argument("--a002-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cb_ids, cb_f, cb_y, cb_p = load_oof(os.path.join(args.a004_dir, "a004_oof_catboost_token.csv"))
    lg_ids, lg_f, lg_y, lg_p = load_oof(os.path.join(args.a004_dir, "a004_oof_lgbm_shallow.csv"))
    hg_ids, hg_f, hg_y, hg_p = load_oof(os.path.join(args.a004_dir, "a004_oof_hgb_ordinal.csv"))
    b_ids, b_f, b_y, b_saved = load_oof(os.path.join(args.a004_dir, "a004_oof_B.csv"))
    n_ids, n_f, n_y, n_p = load_oof(os.path.join(args.a002_dir, "a002_oof_tabm_plr.csv"))

    for name, ii, ff, yy in [
        ("lgbm_shallow", lg_ids, lg_f, lg_y),
        ("hgb_ordinal", hg_ids, hg_f, hg_y),
        ("B_saved", b_ids, b_f, b_y),
        ("tabm_plr", n_ids, n_f, n_y),
    ]:
        assert np.array_equal(cb_ids, ii), f"ID mismatch: {name}"
        assert np.array_equal(cb_f, ff), f"Fold mismatch: {name}"
        assert np.array_equal(cb_y, yy), f"Label mismatch: {name}"

    digest = compute_split_digest(cb_ids, cb_f, cb_y)
    B = (rank_norm(cb_p) + rank_norm(lg_p) + rank_norm(hg_p)) / 3.0
    max_b_diff = float(np.max(np.abs(B - b_saved)))
    assert max_b_diff < 1e-12, f"Saved B mismatch: max_diff={max_b_diff}"

    RN = rank_norm(n_p)
    EN = (3.0 * B + RN) / 4.0

    auc_B = fast_auc(cb_y, B)
    auc_N = fast_auc(cb_y, n_p)
    auc_EN = fast_auc(cb_y, EN)
    delta_EN_B = auc_EN - auc_B
    delta_N_B = auc_N - auc_B

    fold_deltas_EN_B = []
    for f in range(5):
        m = cb_f == f
        fold_deltas_EN_B.append(fast_auc(cb_y[m], EN[m]) - fast_auc(cb_y[m], B[m]))
    pos_folds = int(sum(d > 0.0 for d in fold_deltas_EN_B))

    # Paired stratified bootstrap: 2000 reps, seed 2031, fold x y (10 strata)
    rng = np.random.default_rng(2031)
    strata = [np.flatnonzero((cb_f == f) & (cb_y == lbl)) for f in range(5) for lbl in (0, 1)]
    boot_delta = np.empty(2000, dtype=np.float64)
    boot_EN = np.empty(2000, dtype=np.float64)
    boot_B = np.empty(2000, dtype=np.float64)
    for b in range(2000):
        idx = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
        yt = cb_y[idx]
        a_en = fast_auc(yt, EN[idx])
        a_b = fast_auc(yt, B[idx])
        boot_EN[b] = a_en
        boot_B[b] = a_b
        boot_delta[b] = a_en - a_b

    lower95 = float(np.quantile(boot_delta, 0.025))
    upper95 = float(np.quantile(boot_delta, 0.975))
    lower90 = float(np.quantile(boot_EN, 0.10))
    verdict = classify_gate(delta_EN_B, lower95, upper95, pos_folds)

    output = {
        "stage": "A-005.base",
        "split_digest": digest,
        "max_saved_B_diff": max_b_diff,
        "auc_B": auc_B,
        "auc_N_standalone": auc_N,
        "portfolio_auc": auc_EN,
        "paired_delta": delta_EN_B,
        "standalone_N_minus_B": delta_N_B,
        "ci95": {"lower95": lower95, "upper95": upper95},
        "fold_deltas": fold_deltas_EN_B,
        "positive_folds": pos_folds,
        "gate_verdict": verdict,
        "lower90": lower90,
        "path_b_portfolio_pass": bool(auc_EN >= 0.8366 and lower90 > 0.8355),
        "bootstrap": {
            "n_replicates": 2000,
            "seed": 2031,
            "strata": "fold x y (10 strata)",
            "B_lower90": float(np.quantile(boot_B, 0.10)),
            "EN_ci95": [float(np.quantile(boot_EN, 0.025)), float(np.quantile(boot_EN, 0.975))],
            "scope": "Fixed scores and ranks, same resampled rows for all contrasts. Excludes training and selection variance.",
        },
        "elapsed_seconds": round(float(time.time() - t0), 3),
        "submitted": False,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print("A005_BASE_OUTPUT_JSON=" + json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
