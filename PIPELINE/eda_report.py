#!/usr/bin/env python3
"""Reproducible quantitative EDA script for Kaggle Playground Series S6E12.

Usage:
    python3 PIPELINE/eda_report.py --train /path/to/train.csv --out PIPELINE/eda_report_results.json

Conventions:
- Target encoding: attrition == "Yes" -> 1, "No" -> 0.
- Boolean encoding: uses_ai_tools_at_work == "True" -> 1.0, "False" -> 0.0.
- Standard deviation: population std (ddof=0), sqrt(E[X^2] - E[X]^2).
- Correlation: Pearson / point-biserial r = Cov(X, Y) / (std_pop(X) * std_pop(Y)).
- Interval binning: half-open intervals [left, right) except the rightmost unbounded bin [last, +inf).
- Duplicate feature row check: exact tuple equality over all 27 feature columns (excluding 'id' and 'attrition').
"""
import argparse
import collections
import csv
import json
import math
from pathlib import Path

NUMERIC_AND_BOOL_COLS = [
    "age",
    "job_level",
    "monthly_income",
    "stock_option_level",
    "salary_hike_pct",
    "years_at_company",
    "total_working_years",
    "years_since_promotion",
    "num_prior_companies",
    "commute_minutes",
    "overtime_hours_per_week",
    "business_travel_days_per_year",
    "training_hours",
    "manager_support_score",
    "burnout_score",
    "engagement_score",
    "work_life_balance_score",
    "performance_rating",
    "last_review_score",
    "perceived_ai_job_risk",
    "uses_ai_tools_at_work",
]


def bin_burnout_or_engagement(v: float) -> str:
    if v < 3.0:
        return "(-inf, 3.0)"
    if v < 5.0:
        return "[3.0, 5.0)"
    if v < 7.0:
        return "[5.0, 7.0)"
    if v < 8.5:
        return "[7.0, 8.5)"
    return "[8.5, +inf)"


def bin_overtime(v: float) -> str:
    if v < 2.0:
        return "[0, 2)"
    if v < 5.0:
        return "[2, 5)"
    if v < 10.0:
        return "[5, 10)"
    if v < 15.0:
        return "[10, 15)"
    return "[15, +inf)"


def bin_income(v: float) -> str:
    if v < 4000.0:
        return "(-inf, 4000)"
    if v < 7000.0:
        return "[4000, 7000)"
    if v < 11000.0:
        return "[7000, 11000)"
    return "[11000, +inf)"


def run_eda(train_path: Path) -> dict:
    n = 0
    sy = 0
    sx = {c: 0.0 for c in NUMERIC_AND_BOOL_COLS}
    sx2 = {c: 0.0 for c in NUMERIC_AND_BOOL_COLS}
    sxy = {c: 0.0 for c in NUMERIC_AND_BOOL_COLS}

    groups = {
        "burnout_score": collections.defaultdict(lambda: [0, 0]),
        "engagement_score": collections.defaultdict(lambda: [0, 0]),
        "overtime_hours_per_week": collections.defaultdict(lambda: [0, 0]),
        "work_mode": collections.defaultdict(lambda: [0, 0]),
        "monthly_income": collections.defaultdict(lambda: [0, 0]),
        "uses_ai_tools_at_work": collections.defaultdict(lambda: [0, 0]),
    }

    seen_features = set()
    duplicate_feature_rows = 0

    with train_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        feature_cols = [c for c in reader.fieldnames if c not in ("id", "attrition")]
        for row in reader:
            n += 1
            y = 1 if row["attrition"] == "Yes" else 0
            sy += y

            feat_key = tuple(row[c] for c in feature_cols)
            if feat_key in seen_features:
                duplicate_feature_rows += 1
            else:
                seen_features.add(feat_key)

            for c in NUMERIC_AND_BOOL_COLS:
                if c == "uses_ai_tools_at_work":
                    v = 1.0 if row[c] == "True" else 0.0
                else:
                    v = float(row[c])
                sx[c] += v
                sx2[c] += v * v
                sxy[c] += v * y

            b_key = bin_burnout_or_engagement(float(row["burnout_score"]))
            groups["burnout_score"][b_key][0] += 1
            groups["burnout_score"][b_key][1] += y

            e_key = bin_burnout_or_engagement(float(row["engagement_score"]))
            groups["engagement_score"][e_key][0] += 1
            groups["engagement_score"][e_key][1] += y

            o_key = bin_overtime(float(row["overtime_hours_per_week"]))
            groups["overtime_hours_per_week"][o_key][0] += 1
            groups["overtime_hours_per_week"][o_key][1] += y

            w_key = row["work_mode"]
            groups["work_mode"][w_key][0] += 1
            groups["work_mode"][w_key][1] += y

            i_key = bin_income(float(row["monthly_income"]))
            groups["monthly_income"][i_key][0] += 1
            groups["monthly_income"][i_key][1] += y

            a_key = row["uses_ai_tools_at_work"]
            groups["uses_ai_tools_at_work"][a_key][0] += 1
            groups["uses_ai_tools_at_work"][a_key][1] += y

    my = sy / n
    vy = my * (1.0 - my)

    correlations = []
    for c in NUMERIC_AND_BOOL_COLS:
        mx = sx[c] / n
        vx = max(sx2[c] / n - mx * mx, 0.0)
        cov = sxy[c] / n - mx * my
        r = cov / math.sqrt(vx * vy) if vx > 0.0 else 0.0
        correlations.append(
            {
                "feature": c,
                "r_point_biserial": round(r, 6),
                "r_display_4dp": round(r, 4),
                "mean": round(mx, 4),
                "std_pop_ddof0": round(math.sqrt(vx), 4),
            }
        )
    correlations.sort(key=lambda d: abs(d["r_point_biserial"]), reverse=True)

    order_map = {
        "burnout_score": ["(-inf, 3.0)", "[3.0, 5.0)", "[5.0, 7.0)", "[7.0, 8.5)", "[8.5, +inf)"],
        "engagement_score": ["(-inf, 3.0)", "[3.0, 5.0)", "[5.0, 7.0)", "[7.0, 8.5)", "[8.5, +inf)"],
        "overtime_hours_per_week": ["[0, 2)", "[2, 5)", "[5, 10)", "[10, 15)", "[15, +inf)"],
        "work_mode": ["Hybrid", "Onsite", "Remote"],
        "monthly_income": ["(-inf, 4000)", "[4000, 7000)", "[7000, 11000)", "[11000, +inf)"],
        "uses_ai_tools_at_work": ["False", "True"],
    }

    binned_attrition = {}
    for col, keys in order_map.items():
        rows_out = []
        for k in keys:
            tot, pos = groups[col][k]
            rows_out.append(
                {
                    "bin": k,
                    "n_rows": tot,
                    "n_yes": pos,
                    "share_pct": round(100.0 * tot / n, 4),
                    "attrition_rate_pct": round(100.0 * pos / tot, 4) if tot else 0.0,
                    "attrition_rate_display_2dp": round(100.0 * pos / tot, 2) if tot else 0.0,
                }
            )
        binned_attrition[col] = rows_out

    return {
        "dataset": "playground-series-s6e12/train.csv",
        "conventions": {
            "target_encoding": {"Yes": 1, "No": 0},
            "bool_encoding": {"True": 1.0, "False": 0.0},
            "std_convention": "population standard deviation (ddof=0)",
            "correlation_formula": "point-biserial / Pearson r = Cov(X, Y) / (std_pop(X) * std_pop(Y))",
            "binning_convention": "half-open intervals [left, right), rightmost unbounded [last, +inf)",
            "rounding": "raw counts exact integers; display rates rounded to 2 decimal places, r to 4 decimal places",
        },
        "summary": {
            "n_rows": n,
            "n_yes": sy,
            "n_no": n - sy,
            "prevalence_yes_pct": round(100.0 * sy / n, 4),
            "duplicate_feature_rows": duplicate_feature_rows,
        },
        "point_biserial_correlations": correlations,
        "binned_attrition": binned_attrition,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    result = run_eda(args.train)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} (N={result['summary']['n_rows']}, Yes={result['summary']['n_yes']})")


if __name__ == "__main__":
    main()
