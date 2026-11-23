"""
Feature engineering, schema validation, and transformation helpers for MP021 (Group G108).
Owner: Asmita Srivastava (Data Lead)
"""

import numpy as np
import pandas as pd


def get_feature_names(params):
    """Returns lists of numeric and categorical feature names."""
    num_cols = params["features"]["numeric"]
    cat_cols = params["features"]["categorical"]
    target = params["features"]["target"]
    return num_cols, cat_cols, target


def validate_input_schema(df, expected_features):
    """
    Validates that the DataFrame contains all required feature columns
    and raises ValueError if any mandatory columns are missing.
    """
    missing = [col for col in expected_features if col not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame is missing required features: {missing}")
    return True


def impute_sentinel_screen_hours(series, fill_value=None):
    """
    Replaces sentinel values (< 0, e.g. -999.0) with the median of valid readings.
    """
    s = series.copy().astype(float)
    valid_mask = s >= 0
    if fill_value is None:
        fill_value = float(s[valid_mask].median()) if valid_mask.any() else 5.0
    s[~valid_mask] = fill_value
    return s, fill_value


def convert_rural_plan_limits(plan_series, circle_series, factor=1024.0):
    """
    Converts Rural circle plan limits from MB to GB when recorded in MB (> 50).
    """
    plans = plan_series.copy().astype(float)
    mask = (circle_series == "Rural") & (plans > 50.0)
    plans[mask] = plans[mask] / factor
    return plans
