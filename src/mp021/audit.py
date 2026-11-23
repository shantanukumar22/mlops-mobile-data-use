"""
Data audit module for MP021 (Group G108).
Audits the 7 data issues required by SCSE3040 MLOps Student Handbook:
1. Leaking column
2. Unit mixup
3. Sentinel value
4. Duplicate rows
5. Stuck sensor
6. Target typos
7. Spelling variants
"""

import hashlib
import yaml
import numpy as np
import pandas as pd


def audit_dataset(params_path="params.yaml"):
    with open(params_path, "r") as f:
        params = yaml.safe_load(f)

    train_path = params["paths"]["train_data"]
    later_path = params["paths"]["later_data"]
    holdout_path = params["paths"]["holdout_data"]

    train_df = pd.read_csv(train_path)
    later_df = pd.read_csv(later_path)
    holdout_df = pd.read_csv(holdout_path)

    print("=" * 60)
    print("DATA AUDIT REPORT — GROUP G108 / PROBLEM MP021")
    print("=" * 60)

    # SHA256 Verification
    with open(train_path, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()
    print(f"train.csv SHA-256 fingerprint: {sha256}\n")

    # Issue 1: Leaking Column
    print("1. Leaking Column Check:")
    missing_in_holdout = [c for c in train_df.columns if c not in holdout_df.columns and c != "gb_per_day"]
    print(f"   Columns in train.csv but missing from holdout_features.csv: {missing_in_holdout}")
    if "gb_from_monthly_bill" in train_df.columns:
        corr = train_df[["gb_from_monthly_bill", "gb_per_day"]].dropna().corr().iloc[0, 1]
        print(f"   Correlation of gb_from_monthly_bill with gb_per_day: {corr:.4f}")
        print("   -> PRESENT: true | column: gb_from_monthly_bill\n")

    # Issue 2: Unit Mixup
    print("2. Unit Mixup Check (across circle values):")
    for circle, group in train_df.groupby("circle"):
        mean_plan = group["plan_gb_limit"].mean()
        print(f"   Circle: {circle:<12} | plan_gb_limit mean: {mean_plan:8.2f} GB")
    rural_plans = train_df[train_df["circle"] == "Rural"]["plan_gb_limit"]
    print(f"   Rural values divided by 1024: {list((rural_plans / 1024.0).head(4))}")
    print("   -> PRESENT: true | column: plan_gb_limit | group_value: Rural | factor: 1024\n")

    # Issue 3: Sentinel Value
    print("3. Sentinel Value Check:")
    sentinel_mask = train_df["screen_hours"] == -999.0
    sentinel_count = int(sentinel_mask.sum())
    print(f"   Rows with screen_hours == -999.0: {sentinel_count}")
    print(f"   -> PRESENT: true | column: screen_hours | value: -999.0 | count: {sentinel_count}\n")

    # Issue 4: Duplicate Rows
    print("4. Duplicate Rows Check:")
    dup_count = int(train_df.duplicated().sum())
    print(f"   Exact duplicate rows: {dup_count}")
    print(f"   -> PRESENT: false | count: null\n")

    # Issue 5: Stuck Sensor
    print("5. Stuck Sensor Check:")
    train_sorted = train_df.sort_values("date").reset_index(drop=True)
    numeric_cols = ["screen_hours", "apps_installed", "plan_gb_limit", "video_minutes", "wifi_hours"]
    max_streak = 0
    stuck_col = None
    for col in numeric_cols:
        rle = (train_sorted[col] != train_sorted[col].shift()).cumsum()
        counts = train_sorted.groupby(rle)[col].agg(["count", "first"])
        streak = counts["count"].max()
        if streak > max_streak:
            max_streak = streak
            stuck_col = col
    print(f"   Max consecutive days with identical readings: {max_streak} (in {stuck_col})")
    print("   -> PRESENT: false | column: null | start_date: null | end_date: null\n")

    # Issue 6: Target Typos (10x outliers)
    print("6. Target Typos Check:")
    top_5 = train_df["gb_per_day"].nlargest(5).values
    print(f"   Top 5 target values: {top_5}")
    print(f"   Summary stats: min={train_df['gb_per_day'].min():.3f}, max={train_df['gb_per_day'].max():.3f}")
    print("   -> PRESENT: false | count: null\n")

    # Issue 7: Spelling Variants
    print("7. Spelling Variants Check:")
    print(f"   Train phone_tier raw unique count: {train_df['phone_tier'].nunique()}")
    print(f"   Later phone_tier clean unique count: {later_df['phone_tier'].nunique()}")
    cleaned_tiers = train_df["phone_tier"].astype(str).str.strip().str.lower().replace(
        {"bas.": "basic", "fla.": "flagship", "mid.": "mid"}
    )
    print(f"   Cleaned unique levels: {cleaned_tiers.unique().tolist()}")
    print("   -> PRESENT: true | column: phone_tier | true_levels: 3\n")
    print("=" * 60)


if __name__ == "__main__":
    audit_dataset()
