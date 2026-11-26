"""
Unit tests for data preprocessing and cleaning transformations.
These tests use in-memory synthetic DataFrames so they do NOT depend on external CSVs.
"""

import pandas as pd
import numpy as np
import pytest
from src.mp021.data import clean_dataframe, create_pipeline
from sklearn.linear_model import Ridge


def test_unit_mixup_correction():
    """Verify that Rural plan_gb_limit values (>50 MB) are divided by 1024."""
    mock_df = pd.DataFrame({
        "plan_gb_limit": [4915.2, 3072.0, 3.0, 5.0],
        "circle": ["Rural", "Rural", "Urban", "Semi-urban"]
    })
    cleaned, _ = clean_dataframe(mock_df)
    assert np.isclose(cleaned.loc[0, "plan_gb_limit"], 4.8)
    assert np.isclose(cleaned.loc[1, "plan_gb_limit"], 3.0)
    assert np.isclose(cleaned.loc[2, "plan_gb_limit"], 3.0)
    assert np.isclose(cleaned.loc[3, "plan_gb_limit"], 5.0)


def test_sentinel_value_imputation():
    """Verify that screen_hours with sentinel value -999.0 is imputed with median of valid values."""
    mock_df = pd.DataFrame({
        "screen_hours": [4.0, 6.0, 8.0, -999.0],
        "circle": ["Urban", "Urban", "Urban", "Urban"]
    })
    cleaned, median = clean_dataframe(mock_df)
    assert median == 6.0
    assert cleaned.loc[3, "screen_hours"] == 6.0
    assert (cleaned["screen_hours"] >= 0).all()


def test_spelling_variants_normalization():
    """Verify that phone_tier categories are stripped, lowercased, and mapped to 3 clean levels."""
    mock_df = pd.DataFrame({
        "phone_tier": [" basic ", "BASIC", "bas.", "mid.", " FLAGSHIP ", "fla."]
    })
    cleaned, _ = clean_dataframe(mock_df)
    expected = ["basic", "basic", "basic", "mid", "flagship", "flagship"]
    assert cleaned["phone_tier"].tolist() == expected


def test_leaking_columns_dropped():
    """Verify that leaking column gb_from_monthly_bill and metadata columns are removed."""
    mock_df = pd.DataFrame({
        "record_id": ["R001"],
        "date": ["2026-01-01"],
        "gb_from_monthly_bill": [3.45],
        "age": [30],
        "circle": ["Urban"]
    })
    cleaned, _ = clean_dataframe(mock_df)
    assert "gb_from_monthly_bill" not in cleaned.columns
    assert "record_id" not in cleaned.columns
    assert "date" not in cleaned.columns
