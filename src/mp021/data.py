"""
Data preprocessing and feature engineering pipeline for MP021 (Group G108).
Handles data loading, cleaning transformations, and sklearn ColumnTransformer.
"""

import yaml
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from src.mp021.features import (
    get_feature_names,
    impute_sentinel_screen_hours,
    convert_rural_plan_limits,
    validate_input_schema
)


def load_params(params_path="params.yaml"):
    with open(params_path, "r") as f:
        return yaml.safe_load(f)


def clean_dataframe(df, params=None, screen_hours_median=None):
    """
    Cleans DataFrame according to client specifications and audited issues:
    1. Fix unit mixup in plan_gb_limit for Rural circle (divided by 1024).
    2. Replace sentinel -999.0 in screen_hours with median.
    3. Normalize spelling variants in phone_tier.
    4. Drops leaking columns (gb_from_monthly_bill) if present.
    """
    if params is None:
        params = load_params()

    d = df.copy()

    # 1. Unit mixup fix (Rural plan_gb_limit in MB -> convert to GB)
    if "plan_gb_limit" in d.columns and "circle" in d.columns:
        factor = float(params.get("data_cleaning", {}).get("unit_mixup", {}).get("factor", 1024.0))
        d["plan_gb_limit"] = convert_rural_plan_limits(d["plan_gb_limit"], d["circle"], factor=factor)

    # 2. Sentinel value imputation for screen_hours (-999.0)
    if "screen_hours" in d.columns:
        d["screen_hours"], screen_hours_median = impute_sentinel_screen_hours(
            d["screen_hours"], fill_value=screen_hours_median
        )

    # 3. Spelling variants in phone_tier
    if "phone_tier" in d.columns:
        d["phone_tier"] = d["phone_tier"].astype(str).str.strip().str.lower()
        tier_mappings = params.get("data_cleaning", {}).get("spelling_variants", {}).get("mappings", {
            "bas.": "basic",
            "fla.": "flagship",
            "mid.": "mid"
        })
        d["phone_tier"] = d["phone_tier"].replace(tier_mappings)

    # 4. Drop leaking and non-feature columns
    drop_cols = ["record_id", "date", "gb_from_monthly_bill"]
    cols_to_drop = [c for c in drop_cols if c in d.columns]
    if cols_to_drop:
        d = d.drop(columns=cols_to_drop)

    return d, screen_hours_median


def get_preprocessor(params=None):
    """
    Returns sklearn ColumnTransformer for numeric and categorical features.
    """
    if params is None:
        params = load_params()

    num_cols, cat_cols, _ = get_feature_names(params)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        ]
    )
    return preprocessor


def create_pipeline(regressor, params=None):
    """
    Returns an end-to-end Pipeline combining preprocessor and regressor.
    """
    preprocessor = get_preprocessor(params)
    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor)
    ])
