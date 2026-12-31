"""AG-LLM-10000W: Regularized Zero-Shot 10,000-Weight HR Domain Formula (Track A).

Author: Antigravity
Method: Pure zero-shot domain reasoning (NO supervised fitting on target `attrition`).
All 10,000 weights are constructed analytically from HR / Organizational Psychology /
Labor Economics theories (JD-R model, Adams' Equity Theory, Siegrist Effort-Reward
Imbalance, Career Stagnation, AI Disruption Anxiety) using ONLY unsupervised X stats.

Anti-Overfitting / Anti-Misspecification Regularization:
  1. Discrete Laplacian Smoothing on all 1D curves (50 knots) and 2D surfaces (16x16)
     to enforce smoothness (Tikhonov / spline-curvature penalty).
  2. Hierarchical L2 Shrinkage on higher-order interactions (Layer 4 & Layer 5 shrunk
     relative to main effects so additive domain signal dominates).
  3. Extreme-Tail Damping (soft-clipping outside [p02, p98]) so rare outlier bins
     cannot blow up predictions.

Exact Weight Budget (Total = 10,000 explicit weights):
  Layer 1: 20 raw numeric features x 50-knot smoothed curves        = 1,000 weights
  Layer 2:  7 categorical features (all exact levels)               =    49 weights
  Layer 3: 20 engineered HR domain indices x 50-knot smoothed       = 1,000 weights
  Layer 4: 28 2D HR interaction surfaces x (16x16 smoothed grids)   = 7,168 weights
  Layer 5:  9 Categorical x Continuous smoothed interaction tables  =   783 weights
  TOTAL                                                             = 10,000 weights

Outputs:
  - submission_llm.csv          (id,attrition for 299,867 test rows)
  - ag_llm_10000w_result.json   (honest zero-shot ROC AUC on 699,689 train rows & 5 folds)
"""
import glob
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXPECTED_DIGEST = "6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67"


def split_digest(ids, fold, y):
    order = np.argsort(ids, kind="stable")
    rows = "".join(
        f"{i},{f},{t}\n"
        for i, f, t in zip(ids[order].tolist(), fold[order].tolist(), y[order].tolist())
    )
    return hashlib.sha256(rows.encode("utf-8")).hexdigest()


def find_data_dir():
    for pattern in [
        "/kaggle/input/playground-series-s6e12",
        "/kaggle/input/competitions/playground-series-s6e12",
    ]:
        if os.path.isdir(pattern) and os.path.exists(os.path.join(pattern, "train.csv")):
            return pattern
    hits = glob.glob("/kaggle/input/**/train.csv", recursive=True) + glob.glob("./**/train.csv", recursive=True)
    if hits:
        return os.path.dirname(hits[0]) or "."
    raise FileNotFoundError("Could not locate train.csv and test.csv")


def zscore(x, mu, sd):
    return (x - mu) / (sd + 1e-6)


def softplus(x):
    return np.log1p(np.exp(np.clip(x, -20.0, 20.0)))


def smooth_1d(w, steps=4, alpha=0.35):
    """Discrete 1D Laplacian smoothing (curvature regularization)."""
    out = w.astype(np.float64).copy()
    for _ in range(steps):
        nxt = out.copy()
        nxt[1:-1] = (1.0 - alpha) * out[1:-1] + 0.5 * alpha * (out[:-2] + out[2:])
        nxt[0] = (1.0 - 0.5 * alpha) * out[0] + 0.5 * alpha * out[1]
        nxt[-1] = (1.0 - 0.5 * alpha) * out[-1] + 0.5 * alpha * out[-2]
        out = nxt
    return out


def smooth_2d(g, steps=4, alpha=0.40):
    """Discrete 2D Laplacian smoothing + L2 damping to prevent grid variance."""
    out = g.astype(np.float64).copy()
    for _ in range(steps):
        pad = np.pad(out, 1, mode="edge")
        avg = 0.25 * (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:])
        out = (1.0 - alpha) * out + alpha * avg
    return out


def eval_1d_curve(x, knots, weights):
    return np.interp(x, knots, weights)


def eval_2d_grid(x, y, x_knots, y_knots, grid_w):
    nx, ny = len(x_knots), len(y_knots)
    ix = np.clip(np.searchsorted(x_knots, x, side="right") - 1, 0, nx - 2)
    iy = np.clip(np.searchsorted(y_knots, y, side="right") - 1, 0, ny - 2)
    tx = np.clip((x - x_knots[ix]) / (x_knots[ix + 1] - x_knots[ix] + 1e-9), 0.0, 1.0)
    ty = np.clip((y - y_knots[iy]) / (y_knots[iy + 1] - y_knots[iy] + 1e-9), 0.0, 1.0)
    w00 = grid_w[ix, iy]
    w10 = grid_w[ix + 1, iy]
    w01 = grid_w[ix, iy + 1]
    w11 = grid_w[ix + 1, iy + 1]
    return (1 - tx) * (1 - ty) * w00 + tx * (1 - ty) * w10 + (1 - tx) * ty * w01 + tx * ty * w11


def build_engineered_features(df, ref_stats):
    """Compute 20 real-world HR / organizational psychology indices (100% unsupervised)."""
    out = {}
    role_med = df["job_role"].map(ref_stats["role_med_income"]).fillna(ref_stats["global_med_income"]).to_numpy(dtype=np.float64)
    dl_key = df["department"].astype(str) + "__" + df["job_level"].astype(str)
    dl_med = dl_key.map(ref_stats["dl_med_income"]).fillna(ref_stats["global_med_income"]).to_numpy(dtype=np.float64)

    inc = df["monthly_income"].to_numpy(dtype=np.float64)
    burn = df["burnout_score"].to_numpy(dtype=np.float64)
    ot = df["overtime_hours_per_week"].to_numpy(dtype=np.float64)
    wlb = df["work_life_balance_score"].to_numpy(dtype=np.float64)
    mgr = df["manager_support_score"].to_numpy(dtype=np.float64)
    eng = df["engagement_score"].to_numpy(dtype=np.float64)
    perf = df["performance_rating"].to_numpy(dtype=np.float64)
    rev = df["last_review_score"].to_numpy(dtype=np.float64)
    hike = df["salary_hike_pct"].to_numpy(dtype=np.float64)
    ysp = df["years_since_promotion"].to_numpy(dtype=np.float64)
    yac = df["years_at_company"].to_numpy(dtype=np.float64)
    twy = df["total_working_years"].to_numpy(dtype=np.float64)
    npc = df["num_prior_companies"].to_numpy(dtype=np.float64)
    com = df["commute_minutes"].to_numpy(dtype=np.float64)
    trv = df["business_travel_days_per_year"].to_numpy(dtype=np.float64)
    trn = df["training_hours"].to_numpy(dtype=np.float64)
    stk = df["stock_option_level"].to_numpy(dtype=np.float64)
    air = df["perceived_ai_job_risk"].to_numpy(dtype=np.float64)

    wm_factor = df["work_mode"].map({"Onsite": 1.0, "Hybrid": 0.5, "Remote": 0.0}).fillna(0.5).to_numpy(dtype=np.float64)
    uses_ai = (df["uses_ai_tools_at_work"].astype(str) == "True").to_numpy(dtype=np.float64)

    mu, sd = ref_stats["mu"], ref_stats["sd"]
    z_burn = zscore(burn, mu["burnout_score"], sd["burnout_score"])
    z_ot = zscore(ot, mu["overtime_hours_per_week"], sd["overtime_hours_per_week"])
    z_wlb = zscore(wlb, mu["work_life_balance_score"], sd["work_life_balance_score"])
    z_mgr = zscore(mgr, mu["manager_support_score"], sd["manager_support_score"])
    z_eng = zscore(eng, mu["engagement_score"], sd["engagement_score"])
    z_perf = zscore(perf, mu["performance_rating"], sd["performance_rating"])
    z_hike = zscore(hike, mu["salary_hike_pct"], sd["salary_hike_pct"])
    z_ysp = zscore(ysp, mu["years_since_promotion"], sd["years_since_promotion"])
    z_yac = zscore(yac, mu["years_at_company"], sd["years_at_company"])
    z_inc = zscore(inc, mu["monthly_income"], sd["monthly_income"])
    z_trn = zscore(trn, mu["training_hours"], sd["training_hours"])
    z_trv = zscore(trv, mu["business_travel_days_per_year"], sd["business_travel_days_per_year"])

    out["income_vs_role_median"] = np.log(np.maximum(inc, 1.0) / np.maximum(role_med, 1.0))
    out["income_vs_dept_level_median"] = np.log(np.maximum(inc, 1.0) / np.maximum(dl_med, 1.0))
    out["jdr_strain_index"] = z_burn + z_ot - z_wlb - z_mgr
    out["motivation_deficit"] = -z_eng - z_mgr - z_wlb
    out["effort_reward_imbalance"] = z_ot + 0.5 * z_perf - z_hike - 2.0 * out["income_vs_role_median"]
    out["promotion_stagnation_ratio"] = ysp / (yac + 1.0)
    out["effective_commute_burden"] = com * wm_factor
    weekly_hours = 40.0 + ot + (out["effective_commute_burden"] * 10.0 / 60.0)
    out["hourly_effective_wage"] = inc / (4.33 * weekly_hours)
    out["high_performer_flight_risk"] = (
        np.maximum(0.0, perf - 3.5) * np.maximum(0.0, 12.0 - hike)
        + np.maximum(0.0, rev - 8.0) * np.maximum(0.0, ysp - 2.0)
    )
    out["ai_vulnerability_gap"] = air * np.where(uses_ai > 0.5, 0.75, 1.25)
    out["golden_handcuffs"] = stk + 0.5 * z_inc + 0.3 * z_yac
    out["job_hopping_rate"] = npc / (twy + 2.0)
    out["loyalty_ratio"] = yac / (twy + 1.0)
    out["growth_opportunity"] = z_trn - z_ysp + 0.5 * z_hike
    out["work_intensity"] = z_ot + 0.4 * z_trv + 0.6 * z_burn
    # 5 additional real-world HR indices
    out["pay_per_tenure_year"] = np.log1p(inc / (yac + 1.0))
    out["promotion_gap_vs_experience"] = ysp / (twy + 1.0)
    out["psychological_safety_index"] = 0.5 * z_mgr + 0.5 * z_eng - 0.5 * z_burn
    out["overtime_per_dollar"] = ot / (inc / 1000.0 + 0.5)
    out["commute_to_wlb_stress"] = out["effective_commute_burden"] / (wlb + 1.0)
    return out


def build_10000_weights(train_df):
    """Construct EXACTLY 10,000 regularized zero-shot HR weights using ONLY X."""
    num_cols = [
        "age", "job_level", "monthly_income", "stock_option_level", "salary_hike_pct",
        "years_at_company", "total_working_years", "years_since_promotion",
        "num_prior_companies", "commute_minutes", "overtime_hours_per_week",
        "business_travel_days_per_year", "training_hours", "manager_support_score",
        "burnout_score", "engagement_score", "work_life_balance_score",
        "performance_rating", "last_review_score", "perceived_ai_job_risk",
    ]
    ref_stats = dict(
        mu={c: float(train_df[c].mean()) for c in num_cols},
        sd={c: float(train_df[c].std()) for c in num_cols},
        global_med_income=float(train_df["monthly_income"].median()),
        role_med_income=train_df.groupby("job_role")["monthly_income"].median().to_dict(),
        dl_med_income=(
            train_df.assign(_k=train_df["department"].astype(str) + "__" + train_df["job_level"].astype(str))
            .groupby("_k")["monthly_income"]
            .median()
            .to_dict()
        ),
    )

    eng_tr = build_engineered_features(train_df, ref_stats)
    # Tail-damped quantile grids [0.01 .. 0.99] so rare extreme outliers never extrapolate wildly
    q50 = np.linspace(0.01, 0.99, 50)
    q16 = np.linspace(0.02, 0.98, 16)

    # ---- LAYER 1: 20 raw numeric features x 50 smoothed knots = 1,000 weights ----
    layer1 = {}
    raw_curves = {
        "burnout_score": lambda x: 0.72 * ((x - 3.9) / 1.5) + 0.28 * softplus((x - 5.2) / 0.9),
        "overtime_hours_per_week": lambda x: 0.58 * ((x - 5.4) / 3.8) + 0.24 * softplus((x - 9.0) / 2.2),
        "manager_support_score": lambda x: -0.62 * ((x - 6.8) / 1.6) + 0.20 * softplus((5.2 - x) / 0.9),
        "engagement_score": lambda x: -0.65 * ((x - 6.6) / 1.4) + 0.22 * softplus((5.2 - x) / 0.9),
        "work_life_balance_score": lambda x: -0.52 * ((x - 6.3) / 1.2) + 0.18 * softplus((5.0 - x) / 0.8),
        "monthly_income": lambda x: -0.55 * np.log(np.maximum(x, 1000.0) / 6443.0) + 0.14 * softplus((4500.0 - x) / 900.0),
        "salary_hike_pct": lambda x: -0.34 * ((x - 11.8) / 2.8) + 0.15 * softplus((9.5 - x) / 1.5),
        "years_since_promotion": lambda x: 0.32 * ((x - 1.4) / 1.5) + 0.16 * softplus((x - 2.5) / 1.0),
        "years_at_company": lambda x: -0.26 * ((x - 7.0) / 3.2) + 0.20 * softplus((2.2 - x) / 0.9),
        "total_working_years": lambda x: -0.20 * ((x - 12.0) / 4.8) + 0.09 * softplus((4.0 - x) / 1.8),
        "age": lambda x: -0.22 * ((x - 35.0) / 8.0) + 0.11 * softplus((27.0 - x) / 3.0),
        "job_level": lambda x: -0.22 * (x - 3.0) + 0.11 * np.maximum(0.0, 2.0 - x),
        "stock_option_level": lambda x: -0.24 * (x - 1.0) + 0.13 * (x < 0.5).astype(np.float64),
        "commute_minutes": lambda x: 0.18 * ((x - 35.0) / 18.0) + 0.11 * softplus((x - 45.0) / 8.0),
        "perceived_ai_job_risk": lambda x: 0.26 * ((x - 4.9) / 1.8) + 0.13 * softplus((x - 6.5) / 1.0),
        "performance_rating": lambda x: -0.10 * (x - 4.0) + 0.07 * np.maximum(0.0, 3.0 - x),
        "last_review_score": lambda x: -0.14 * ((x - 8.5) / 1.1) + 0.07 * softplus((7.2 - x) / 0.7),
        "num_prior_companies": lambda x: 0.14 * ((x - 2.0) / 1.3) + 0.05 * softplus((x - 3.5) / 0.8),
        "business_travel_days_per_year": lambda x: 0.08 * ((x - 7.0) / 8.0) + 0.05 * softplus((x - 18.0) / 5.0),
        "training_hours": lambda x: -0.09 * ((x - 23.0) / 9.5) + 0.04 * softplus((12.0 - x) / 4.0),
    }
    for c in num_cols:
        knots = np.quantile(train_df[c].to_numpy(dtype=np.float64), q50)
        w = smooth_1d(raw_curves[c](knots), steps=5, alpha=0.35)
        layer1[c] = (knots, w)

    # ---- LAYER 2: 7 categorical features (49 exact levels) = 49 weights ----
    layer2 = {
        "gender": {"Male": 0.02, "Female": -0.02, "Non-binary": 0.03, "Prefer not to say": 0.02},
        "marital_status": {"Single": 0.16, "Divorced": 0.04, "Married": -0.12},
        "education_level": {"High School": 0.04, "Bachelors": 0.01, "Masters": -0.01, "PhD": -0.05},
        "department": {
            "Sales": 0.18, "Customer Support": 0.16, "Marketing": 0.06,
            "Operations": 0.03, "Human Resources": 0.01, "Finance": -0.04,
            "Engineering": -0.07, "Research & Development": -0.11,
        },
        "job_role": {
            "Sales Development Rep": 0.22, "Support Specialist": 0.20,
            "Account Executive": 0.12, "Customer Success Manager": 0.08,
            "Marketing Specialist": 0.08, "Recruiter": 0.07,
            "Operations Analyst": 0.05, "Content Strategist": 0.05,
            "QA Engineer": 0.03, "Financial Analyst": 0.02,
            "Support Team Lead": 0.02, "Accountant": 0.00,
            "HR Business Partner": -0.01, "Growth Manager": -0.01,
            "Data Engineer": -0.03, "Software Engineer": -0.03,
            "Product Researcher": -0.04, "Program Manager": -0.05,
            "Operations Manager": -0.06, "Sales Manager": -0.06,
            "HR Manager": -0.08, "Finance Manager": -0.09,
            "Research Scientist": -0.10, "Engineering Manager": -0.11,
            "R&D Manager": -0.13,
        },
        "work_mode": {"Onsite": 0.26, "Hybrid": 0.00, "Remote": -0.22},
        "uses_ai_tools_at_work": {"False": 0.06, "True": -0.04},
    }

    # ---- LAYER 3: 20 engineered HR indices x 50 smoothed knots = 1,000 weights ----
    # Shrunk gently (0.75x) so composite indices reinforce rather than overpower raw curves
    layer3 = {}
    eng_curves = {
        "income_vs_role_median": lambda x: -0.32 * x + 0.12 * softplus((-x - 0.15) / 0.12),
        "income_vs_dept_level_median": lambda x: -0.22 * x + 0.09 * softplus((-x - 0.12) / 0.10),
        "jdr_strain_index": lambda x: 0.20 * x + 0.11 * softplus((x - 1.5) / 0.8),
        "motivation_deficit": lambda x: 0.18 * x + 0.10 * softplus((x - 1.2) / 0.8),
        "effort_reward_imbalance": lambda x: 0.16 * x + 0.09 * softplus((x - 1.2) / 0.8),
        "promotion_stagnation_ratio": lambda x: 0.18 * ((x - 0.22) / 0.18) + 0.09 * softplus((x - 0.45) / 0.15),
        "effective_commute_burden": lambda x: 0.18 * ((x - 20.0) / 16.0) + 0.09 * softplus((x - 35.0) / 8.0),
        "hourly_effective_wage": lambda x: -0.24 * np.log(np.maximum(x, 5.0) / 30.0),
        "high_performer_flight_risk": lambda x: 0.11 * np.log1p(np.maximum(x, 0.0)),
        "ai_vulnerability_gap": lambda x: 0.16 * ((x - 4.7) / 2.2) + 0.09 * softplus((x - 7.0) / 1.2),
        "golden_handcuffs": lambda x: -0.16 * ((x - 1.0) / 1.2),
        "job_hopping_rate": lambda x: 0.12 * ((x - 0.15) / 0.10),
        "loyalty_ratio": lambda x: -0.12 * ((x - 0.55) / 0.22),
        "growth_opportunity": lambda x: -0.12 * (x / 1.3),
        "work_intensity": lambda x: 0.14 * (x / 1.4) + 0.07 * softplus((x - 1.5) / 0.8),
        "pay_per_tenure_year": lambda x: -0.10 * ((x - 6.8) / 0.6),
        "promotion_gap_vs_experience": lambda x: 0.12 * ((x - 0.14) / 0.12),
        "psychological_safety_index": lambda x: -0.18 * (x / 1.1),
        "overtime_per_dollar": lambda x: 0.16 * ((x - 0.9) / 0.7) + 0.07 * softplus((x - 1.8) / 0.5),
        "commute_to_wlb_stress": lambda x: 0.14 * ((x - 2.8) / 2.2) + 0.06 * softplus((x - 5.5) / 1.5),
    }
    for name, fn in eng_curves.items():
        knots = np.quantile(eng_tr[name], q50)
        w = 0.75 * smooth_1d(fn(knots), steps=5, alpha=0.35)
        layer3[name] = (knots, w)

    # ---- LAYER 4: 28 2D HR interaction surfaces x (16x16 smoothed grids) = 7,168 weights ----
    # Hierarchical L2 shrinkage (0.45x) + 2D Laplacian smoothing to eliminate grid variance
    inter_specs = [
        ("burnout_score", "manager_support_score", 0.16, +1, -1),
        ("overtime_hours_per_week", "work_life_balance_score", 0.16, +1, -1),
        ("engagement_score", "burnout_score", 0.16, -1, +1),
        ("engagement_score", "manager_support_score", 0.13, -1, -1),
        ("salary_hike_pct", "engagement_score", 0.11, -1, -1),
        ("salary_hike_pct", "performance_rating", 0.11, -1, +1),
        ("years_since_promotion", "years_at_company", 0.10, +1, +1),
        ("monthly_income", "age", 0.10, -1, -1),
        ("perceived_ai_job_risk", "age", 0.08, +1, -1),
        ("commute_minutes", "work_life_balance_score", 0.10, +1, -1),
        ("stock_option_level", "years_at_company", 0.08, -1, -1),
        ("burnout_score", "overtime_hours_per_week", 0.14, +1, +1),
        ("burnout_score", "work_life_balance_score", 0.14, +1, -1),
        ("overtime_hours_per_week", "manager_support_score", 0.12, +1, -1),
        ("overtime_hours_per_week", "monthly_income", 0.11, +1, -1),
        ("monthly_income", "job_level", 0.11, -1, +1),
        ("monthly_income", "salary_hike_pct", 0.10, -1, -1),
        ("years_since_promotion", "salary_hike_pct", 0.10, +1, -1),
        ("years_since_promotion", "engagement_score", 0.10, +1, -1),
        ("years_at_company", "engagement_score", 0.09, -1, -1),
        ("last_review_score", "salary_hike_pct", 0.09, +1, -1),
        ("last_review_score", "years_since_promotion", 0.08, +1, +1),
        ("perceived_ai_job_risk", "engagement_score", 0.09, +1, -1),
        ("perceived_ai_job_risk", "burnout_score", 0.09, +1, +1),
        ("training_hours", "years_since_promotion", 0.07, -1, +1),
        ("num_prior_companies", "years_at_company", 0.08, +1, -1),
        ("business_travel_days_per_year", "work_life_balance_score", 0.07, +1, -1),
        ("commute_minutes", "overtime_hours_per_week", 0.09, +1, +1),
    ]
    assert len(inter_specs) == 28
    u16 = np.linspace(-1.0, 1.0, 16)
    layer4 = []
    for c1, c2, amp, s1, s2 in inter_specs:
        k1 = np.quantile(train_df[c1].to_numpy(dtype=np.float64), q16)
        k2 = np.quantile(train_df[c2].to_numpy(dtype=np.float64), q16)
        r1 = s1 * u16[:, None]
        r2 = s2 * u16[None, :]
        raw_g = amp * (0.40 * r1 * r2 + 0.60 * np.maximum(0.0, r1) * np.maximum(0.0, r2))
        reg_g = 0.45 * smooth_2d(raw_g, steps=5, alpha=0.40)
        layer4.append((c1, c2, k1, k2, reg_g))

    # ---- LAYER 5: 9 Categorical x Continuous smoothed tables = 783 weights ----
    def make_cat_curve_table(col_vals, cont_series, n_knots, scale_map, fn):
        knots = np.quantile(cont_series.to_numpy(dtype=np.float64), np.linspace(0.02, 0.98, n_knots))
        base = smooth_1d(fn(knots), steps=4, alpha=0.35)
        table = {k: 0.40 * scale_map.get(k, 0.0) * base for k in col_vals}
        return knots, table

    wm_vals = ["Onsite", "Hybrid", "Remote"]
    dept_vals = [
        "Sales", "Customer Support", "Marketing", "Operations",
        "Human Resources", "Finance", "Engineering", "Research & Development",
    ]
    role_vals = sorted(layer2["job_role"].keys())
    ms_vals = ["Single", "Divorced", "Married"]
    ai_vals = ["False", "True"]

    layer5 = {
        # 3 x 15 = 45
        "wm_commute": make_cat_curve_table(
            wm_vals, train_df["commute_minutes"], 15,
            {"Onsite": 1.0, "Hybrid": 0.45, "Remote": 0.0},
            lambda x: 0.22 * ((x - 35.0) / 18.0) + 0.12 * softplus((x - 45.0) / 8.0),
        ),
        # 3 x 15 = 45
        "wm_overtime": make_cat_curve_table(
            wm_vals, train_df["overtime_hours_per_week"], 15,
            {"Onsite": 1.0, "Hybrid": 0.55, "Remote": 0.25},
            lambda x: 0.20 * ((x - 5.4) / 3.8) + 0.10 * softplus((x - 9.0) / 2.2),
        ),
        # 3 x 15 = 45
        "wm_wlb": make_cat_curve_table(
            wm_vals, train_df["work_life_balance_score"], 15,
            {"Onsite": 1.0, "Hybrid": 0.55, "Remote": 0.30},
            lambda x: -0.18 * ((x - 6.3) / 1.2) + 0.08 * softplus((5.0 - x) / 0.8),
        ),
        # 8 x 16 = 128
        "dept_overtime": make_cat_curve_table(
            dept_vals, train_df["overtime_hours_per_week"], 16,
            {"Sales": 1.0, "Customer Support": 1.1, "Operations": 0.8, "Marketing": 0.6,
             "Human Resources": 0.5, "Finance": 0.45, "Engineering": 0.4, "Research & Development": 0.3},
            lambda x: 0.16 * ((x - 5.4) / 3.8) + 0.08 * softplus((x - 9.0) / 2.2),
        ),
        # 8 x 16 = 128
        "dept_burnout": make_cat_curve_table(
            dept_vals, train_df["burnout_score"], 16,
            {"Customer Support": 1.1, "Sales": 1.0, "Operations": 0.8, "Engineering": 0.7,
             "Marketing": 0.6, "Human Resources": 0.55, "Finance": 0.5, "Research & Development": 0.45},
            lambda x: 0.16 * ((x - 3.9) / 1.5) + 0.08 * softplus((x - 5.2) / 0.9),
        ),
        # 8 x 16 = 128
        "dept_mgr": make_cat_curve_table(
            dept_vals, train_df["manager_support_score"], 16,
            {"Customer Support": 1.0, "Sales": 0.95, "Engineering": 0.85, "Operations": 0.75,
             "Marketing": 0.7, "Human Resources": 0.65, "Finance": 0.6, "Research & Development": 0.6},
            lambda x: -0.15 * ((x - 6.8) / 1.6) + 0.07 * softplus((5.2 - x) / 0.9),
        ),
        # 25 x 8 = 200
        "role_pay_equity": make_cat_curve_table(
            role_vals, pd.Series(eng_tr["income_vs_role_median"]), 8,
            {r: 0.7 + 0.3 * (1.0 if "Engineer" in r or "Sales" in r or "Support" in r else 0.0) for r in role_vals},
            lambda x: -0.22 * x + 0.09 * softplus((-x - 0.15) / 0.12),
        ),
        # 3 x 10 = 30
        "ms_overtime": make_cat_curve_table(
            ms_vals, train_df["overtime_hours_per_week"], 10,
            {"Single": 0.85, "Divorced": 0.75, "Married": 0.55},
            lambda x: 0.14 * ((x - 5.4) / 3.8),
        ),
        # 2 x 17 = 34
        "ai_tools_risk": make_cat_curve_table(
            ai_vals, train_df["perceived_ai_job_risk"], 17,
            {"False": 1.15, "True": 0.40},
            lambda x: 0.18 * ((x - 4.9) / 1.8) + 0.09 * softplus((x - 6.5) / 1.0),
        ),
    }

    # Verify EXACT weight count == 10,000
    n_l1 = sum(len(w) for _, w in layer1.values())
    n_l2 = sum(len(d) for d in layer2.values())
    n_l3 = sum(len(w) for _, w in layer3.values())
    n_l4 = sum(g.size for _, _, _, _, g in layer4)
    n_l5 = sum(sum(len(arr) for arr in tbl.values()) for _, tbl in layer5.values())
    total_w = n_l1 + n_l2 + n_l3 + n_l4 + n_l5
    assert total_w == 10000, f"Expected 10000 weights, got {total_w} ({n_l1},{n_l2},{n_l3},{n_l4},{n_l5})"

    return dict(
        ref_stats=ref_stats,
        layer1=layer1,
        layer2=layer2,
        layer3=layer3,
        layer4=layer4,
        layer5=layer5,
        counts=dict(layer1=n_l1, layer2=n_l2, layer3=n_l3, layer4=n_l4, layer5=n_l5, total=total_w),
    )


def score_dataframe(df, model):
    """Apply the regularized 10,000-weight zero-shot HR formula."""
    n = len(df)
    logit = np.full(n, -1.53, dtype=np.float64)

    # Layer 1 (1,000 weights)
    for col, (knots, w) in model["layer1"].items():
        logit += eval_1d_curve(df[col].to_numpy(dtype=np.float64), knots, w)

    # Layer 2 (49 weights)
    for col, mapping in model["layer2"].items():
        logit += df[col].astype(str).map(mapping).fillna(0.0).to_numpy(dtype=np.float64)

    # Layer 3 (1,000 weights)
    eng = build_engineered_features(df, model["ref_stats"])
    for name, (knots, w) in model["layer3"].items():
        logit += eval_1d_curve(eng[name], knots, w)

    # Layer 4 (7,168 weights)
    for c1, c2, k1, k2, g in model["layer4"]:
        logit += eval_2d_grid(
            df[c1].to_numpy(dtype=np.float64),
            df[c2].to_numpy(dtype=np.float64),
            k1,
            k2,
            g,
        )

    # Layer 5 (783 weights)
    l5_specs = [
        ("wm_commute", df["work_mode"].astype(str).to_numpy(), df["commute_minutes"].to_numpy(dtype=np.float64)),
        ("wm_overtime", df["work_mode"].astype(str).to_numpy(), df["overtime_hours_per_week"].to_numpy(dtype=np.float64)),
        ("wm_wlb", df["work_mode"].astype(str).to_numpy(), df["work_life_balance_score"].to_numpy(dtype=np.float64)),
        ("dept_overtime", df["department"].astype(str).to_numpy(), df["overtime_hours_per_week"].to_numpy(dtype=np.float64)),
        ("dept_burnout", df["department"].astype(str).to_numpy(), df["burnout_score"].to_numpy(dtype=np.float64)),
        ("dept_mgr", df["department"].astype(str).to_numpy(), df["manager_support_score"].to_numpy(dtype=np.float64)),
        ("role_pay_equity", df["job_role"].astype(str).to_numpy(), eng["income_vs_role_median"]),
        ("ms_overtime", df["marital_status"].astype(str).to_numpy(), df["overtime_hours_per_week"].to_numpy(dtype=np.float64)),
        ("ai_tools_risk", df["uses_ai_tools_at_work"].astype(str).to_numpy(), df["perceived_ai_job_risk"].to_numpy(dtype=np.float64)),
    ]
    for name, cat_arr, cont_arr in l5_specs:
        knots, tbl = model["layer5"][name]
        for k, w in tbl.items():
            mask = cat_arr == k
            if np.any(mask):
                logit[mask] += eval_1d_curve(cont_arr[mask], knots, w)

    return expit(logit)


def main():
    t0 = time.time()
    data_dir = find_data_dir()
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))

    y = (train_df["attrition"] == "Yes").astype(np.int64).to_numpy()
    train_ids = train_df["id"].to_numpy(dtype=np.int64)
    test_ids = test_df["id"].to_numpy(dtype=np.int64)

    fold = np.empty(len(train_df), dtype=np.int64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for f, (_, va_idx) in enumerate(skf.split(train_df, y)):
        fold[va_idx] = f
    digest = split_digest(train_ids, fold, y)
    assert digest == EXPECTED_DIGEST, f"Digest mismatch: {digest}"

    model = build_10000_weights(train_df.drop(columns=["id", "attrition"]))
    print(f"[INFO] Built regularized zero-shot formula: {model['counts']}", flush=True)

    p_train = score_dataframe(train_df, model)
    p_test = score_dataframe(test_df, model)

    auc_all = float(roc_auc_score(y, p_train))
    fold_aucs = [round(float(roc_auc_score(y[fold == f], p_train[fold == f])), 6) for f in range(5)]
    fold_std = float(np.std(fold_aucs))

    assert len(p_test) == 299867
    assert np.isfinite(p_test).all() and (p_test > 0).all() and (p_test < 1).all()

    sub_path = "submission_llm.csv"
    sub = pd.DataFrame({"id": test_ids, "attrition": p_test})
    sub.to_csv(sub_path, index=False)
    sub_sha = hashlib.sha256(open(sub_path, "rb").read()).hexdigest()

    result = dict(
        id="AG-LLM-10000W",
        track="A (Regularized Zero-Shot 10,000-Weight HR Domain Formula, NO supervised fit on y)",
        split_digest=digest,
        weight_counts=model["counts"],
        regularization=dict(
            laplacian_smoothing_1d="5 steps, alpha=0.35",
            laplacian_smoothing_2d="5 steps, alpha=0.40",
            layer3_shrinkage=0.75,
            layer4_interaction_shrinkage=0.45,
            layer5_cat_cont_shrinkage=0.40,
            tail_damping="quantiles clipped to [p01..p99] (1D) and [p02..p98] (2D/Cat)",
        ),
        zero_shot_train_auc=round(auc_all, 6),
        fold_aucs=fold_aucs,
        fold_auc_std=round(fold_std, 6),
        test_rows=int(len(sub)),
        test_mean=round(float(p_test.mean()), 6),
        test_std=round(float(p_test.std()), 6),
        submission_file=sub_path,
        submission_sha256=sub_sha,
        total_sec=round(time.time() - t0, 2),
    )
    with open("ag_llm_10000w_result.json", "w", encoding="utf-8") as f_out:
        json.dump(result, f_out, indent=2)

    print(
        f"[DONE] Regularized Zero-Shot 10000W ROC AUC = {auc_all:.6f} (fold_std={fold_std:.6f}) | folds={fold_aucs} | {result['total_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
