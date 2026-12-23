"""A-003.cpu — X-only conditional-rank screening on Kaggle CPU (outer train fold 0).

Also checks canonical split digest (sklearn==1.6.1 StratifiedKFold 5, shuffle=True, seed=42)
and logs installed package availability for A-002.
Strictly NO target y access during screening and NO pilot AUC computation.
"""
import glob
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold

SHRINK_K = 100.0
FOLD_INDEX = 0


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


def marginal_mid_rank(sorted_ref: np.ndarray, query_vals: np.ndarray) -> np.ndarray:
    n_ref = float(len(sorted_ref))
    lt = np.searchsorted(sorted_ref, query_vals, side="left")
    gt = np.searchsorted(sorted_ref, query_vals, side="right")
    eq = gt - lt
    return (lt + 0.5 * eq) / n_ref


def compute_mid_rank_arms(
    x_ref: np.ndarray,
    g_ref: np.ndarray,
    x_qry: np.ndarray,
    g_qry: np.ndarray,
    k: float = SHRINK_K,
):
    sorted_ref = np.sort(x_ref)
    m_vals = marginal_mid_rank(sorted_ref, x_qry)
    c_vals = m_vals.copy()

    # Group reference sorted arrays
    ref_order = np.argsort(g_ref, kind="mergesort")
    g_ref_s = g_ref[ref_order]
    x_ref_s = x_ref[ref_order]
    ref_groups, ref_starts, ref_counts = np.unique(g_ref_s, return_index=True, return_counts=True)
    ref_map = {int(g): (int(s), int(cnt)) for g, s, cnt in zip(ref_groups, ref_starts, ref_counts)}

    qry_order = np.argsort(g_qry, kind="mergesort")
    g_qry_s = g_qry[qry_order]
    qry_groups, qry_starts, qry_counts = np.unique(g_qry_s, return_index=True, return_counts=True)

    unseen_rows = 0
    for g, qs, qcnt in zip(qry_groups, qry_starts, qry_counts):
        gi = int(g)
        q_idx = qry_order[qs : qs + qcnt]
        if gi not in ref_map:
            unseen_rows += int(qcnt)
            continue
        rs, rcnt = ref_map[gi]
        arr_r = np.sort(x_ref_s[rs : rs + rcnt])
        xq = x_qry[q_idx]
        lt = np.searchsorted(arr_r, xq, side="left")
        gt = np.searchsorted(arr_r, xq, side="right")
        eq = gt - lt
        c_vals[q_idx] = (lt + 0.5 * eq + k * m_vals[q_idx]) / (float(rcnt) + k)

    # Sanity checks: finite, [0, 1], monotone within every query group
    assert np.all(np.isfinite(m_vals)) and np.all((m_vals >= 0.0) & (m_vals <= 1.0))
    assert np.all(np.isfinite(c_vals)) and np.all((c_vals >= 0.0) & (c_vals <= 1.0))
    for g, qs, qcnt in zip(qry_groups, qry_starts, qry_counts):
        if qcnt < 2:
            continue
        q_idx = qry_order[qs : qs + qcnt]
        sub_ord = np.argsort(x_qry[q_idx], kind="mergesort")
        c_sorted = c_vals[q_idx[sub_ord]]
        assert np.all(np.diff(c_sorted) >= -1e-12), f"Non-monotone C in group {g}"

    unknown_group_rate = float(unseen_rows) / float(len(x_qry))
    return m_vals, c_vals, unknown_group_rate


def compute_ordinary_cdf_mse(
    x_ref: np.ndarray,
    g_ref: np.ndarray,
    x_qry: np.ndarray,
    g_qry: np.ndarray,
    t_min: int,
    t_max: int,
    k: float = SHRINK_K,
):
    """Exact MSE of ordinary <= CDF against 1[x <= t] across shared thresholds t_min..t_max."""
    t_len = int(t_max - t_min + 1)
    n_ref = float(len(x_ref))
    m_all = float(len(x_qry))

    def cum_le(vals: np.ndarray) -> np.ndarray:
        # idx = first k such that vals <= t_min + k
        idx = np.clip(vals - t_min, 0, t_len)
        return np.bincount(idx, minlength=t_len + 1)[:t_len].cumsum(dtype=np.float64)

    ref_le_all = cum_le(x_ref)
    m_cdf = ref_le_all / n_ref
    qry_le_all = cum_le(x_qry)
    sse_m = float(np.sum(qry_le_all * (m_cdf - 1.0) ** 2 + (m_all - qry_le_all) * (m_cdf ** 2)))

    # Group index lookup
    ref_order = np.argsort(g_ref, kind="mergesort")
    g_ref_s = g_ref[ref_order]
    x_ref_s = x_ref[ref_order]
    ref_groups, ref_starts, ref_counts = np.unique(g_ref_s, return_index=True, return_counts=True)
    ref_map = {int(g): (int(s), int(cnt)) for g, s, cnt in zip(ref_groups, ref_starts, ref_counts)}

    qry_order = np.argsort(g_qry, kind="mergesort")
    g_qry_s = g_qry[qry_order]
    x_qry_s = x_qry[qry_order]
    qry_groups, qry_starts, qry_counts = np.unique(g_qry_s, return_index=True, return_counts=True)

    sse_c = 0.0
    for g, qs, qcnt in zip(qry_groups, qry_starts, qry_counts):
        gi = int(g)
        xq = x_qry_s[qs : qs + qcnt]
        q_le = cum_le(xq)
        qf = float(qcnt)
        if gi not in ref_map:
            f_cdf = m_cdf
        else:
            rs, rcnt = ref_map[gi]
            xr = x_ref_s[rs : rs + rcnt]
            r_le = cum_le(xr)
            f_cdf = (r_le + k * m_cdf) / (float(rcnt) + k)
        sse_c += float(np.sum(q_le * (f_cdf - 1.0) ** 2 + (qf - q_le) * (f_cdf ** 2)))

    denom = m_all * float(t_len)
    return sse_m / denom, sse_c / denom, t_len


def check_package(pkg_name: str):
    try:
        return importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> None:
    t0 = time.time()
    assert sklearn.__version__ == "1.6.1", f"Expected sklearn==1.6.1, got {sklearn.__version__}"

    train_path = find_file("train.csv")
    train = pd.read_csv(train_path)
    assert train.shape == (699689, 29), f"Unexpected train shape: {train.shape}"

    ids = train["id"].to_numpy(dtype=np.int64)
    y = (train["attrition"].astype(str).str.lower() == "yes").astype(np.int64).to_numpy()
    assert int(y.sum()) == 124487, f"Unexpected positive count: {int(y.sum())}"

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_arr = np.full(len(train), -1, dtype=np.int64)
    for f, (_, va) in enumerate(skf.split(np.zeros(len(train)), y)):
        fold_arr[va] = f
    assert np.all(fold_arr >= 0)
    split_digest = compute_split_digest(ids, fold_arr, y)

    # Toy unit check: [1, 1, 3] marginal mid-ranks at 1, 2, 3 -> 1/3, 2/3, 5/6
    toy_ref = np.array([10, 10, 30], dtype=np.int64)
    toy_qry = np.array([10, 20, 30], dtype=np.int64)
    toy_res = marginal_mid_rank(toy_ref, toy_qry)
    toy_expected = np.array([1.0 / 3.0, 2.0 / 3.0, 5.0 / 6.0], dtype=np.float64)
    assert np.allclose(toy_res, toy_expected, atol=1e-12), f"Toy check failed: {toy_res}"

    # Drop target completely before X-only screening
    tr0_mask = fold_arr != FOLD_INDEX
    x_raw = train.loc[tr0_mask, "years_since_promotion"].to_numpy(dtype=np.float64)
    g_raw = train.loc[tr0_mask, "years_at_company"].to_numpy(dtype=np.float64)
    del train, y

    max_grid_err = float(np.max(np.abs(10.0 * x_raw - np.rint(10.0 * x_raw))))
    assert max_grid_err < 1e-6, f"Non-tenth values detected: max_grid_err={max_grid_err}"
    x10 = np.rint(10.0 * x_raw).astype(np.int64)
    g_int = np.floor(g_raw + 1e-9).astype(np.int64)

    n_tr0 = len(x10)
    rng_split = np.random.default_rng(730 + FOLD_INDEX)
    perm = rng_split.permutation(n_tr0)
    mid = n_tr0 // 2
    idx_h0 = perm[:mid]
    idx_h1 = perm[mid:]
    assert len(np.intersect1d(idx_h0, idx_h1)) == 0, "Cross-fit halves overlap!"

    # Separate independent streams for placebo permutations
    ss = np.random.SeedSequence(930 + FOLD_INDEX)
    rng_streams = [np.random.default_rng(s) for s in ss.spawn(4)]

    directions = [
        ("half0_to_half1", idx_h0, idx_h1, rng_streams[0], rng_streams[1]),
        ("half1_to_half0", idx_h1, idx_h0, rng_streams[2], rng_streams[3]),
    ]

    dir_results = {}
    for name, ref_idx, qry_idx, rng_pref, rng_pqry in directions:
        xr, gr = x10[ref_idx], g_int[ref_idx]
        xq, gq = x10[qry_idx], g_int[qry_idx]
        t_min, t_max = int(xr.min()), int(xr.max())

        m_feat, c_feat, unk_c = compute_mid_rank_arms(xr, gr, xq, gq, SHRINK_K)
        diff = c_feat - m_feat

        mse_m, mse_c, t_len = compute_ordinary_cdf_mse(xr, gr, xq, gq, t_min, t_max, SHRINK_K)

        # Placebo: independently permute groups in reference and query
        gr_perm = gr[rng_pref.permutation(len(gr))]
        gq_perm = gq[rng_pqry.permutation(len(gq))]
        _, p_feat, unk_p = compute_mid_rank_arms(xr, gr_perm, xq, gq_perm, SHRINK_K)
        _, mse_p, _ = compute_ordinary_cdf_mse(xr, gr_perm, xq, gq_perm, t_min, t_max, SHRINK_K)

        dir_results[name] = {
            "n_ref": int(len(xr)),
            "n_query": int(len(xq)),
            "n_thresholds": int(t_len),
            "threshold_min_years": round(t_min / 10.0, 1),
            "threshold_max_years": round(t_max / 10.0, 1),
            "cdf_mse": {
                "M": mse_m,
                "C": mse_c,
                "P": mse_p,
                "C_minus_M": mse_c - mse_m,
                "C_minus_P": mse_c - mse_p,
            },
            "unknown_group_rate": unk_c,
            "placebo_unknown_group_rate": unk_p,
            "c_minus_m_quantiles": {
                "p01": float(np.quantile(diff, 0.01)),
                "p05": float(np.quantile(diff, 0.05)),
                "p50": float(np.quantile(diff, 0.50)),
                "p95": float(np.quantile(diff, 0.95)),
                "p99": float(np.quantile(diff, 0.99)),
                "std": float(np.std(diff)),
                "max_abs": float(np.max(np.abs(diff))),
            },
            "pass_direction": bool((mse_c < mse_m) and (mse_c < mse_p)),
        }
        print(
            f"[{name}] mse M={mse_m:.8f} C={mse_c:.8f} P={mse_p:.8f} "
            f"unk={unk_c:.6f} pass={dir_results[name]['pass_direction']}",
            flush=True,
        )

    screen_pass = bool(all(v["pass_direction"] for v in dir_results.values()))
    rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0

    pkg_check = {
        pkg: check_package(pkg)
        for pkg in [
            "torch",
            "catboost",
            "lightgbm",
            "xgboost",
            "scikit-learn",
            "tabm",
            "rtdl-num-embeddings",
            "pytabkit",
            "pytorch-lightning",
            "torchmetrics",
        ]
    }

    output = {
        "stage": "A-003.cpu",
        "split_digest": split_digest,
        "outer_train_fold0_rows": int(n_tr0),
        "shrinkage_k": SHRINK_K,
        "max_tenths_grid_error": max_grid_err,
        "n_unique_x": int(len(np.unique(x10))),
        "n_unique_groups": int(len(np.unique(g_int))),
        "unit_checks": {
            "toy_1_1_3_marginal_mid_ranks": [float(v) for v in toy_res],
            "toy_check_pass": True,
            "tenths_grid_pass": True,
            "no_ref_query_overlap": True,
            "finite_and_in_0_1": True,
            "monotone_within_group": True,
        },
        "directions": dir_results,
        "screen_pass": screen_pass,
        "peak_ram_mb": round(rss_mb, 2),
        "elapsed_seconds": round(float(time.time() - t0), 3),
        "kaggle_packages": pkg_check,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
        },
        "submitted": False,
    }

    wd = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
    with open(os.path.join(wd, "a003_cpu_output.json"), "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print("A003_CPU_OUTPUT_JSON=" + json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
