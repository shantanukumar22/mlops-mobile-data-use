"""
Unit tests for model pipeline training, prediction, and champion persistence.
All tests build in-memory synthetic DataFrames so they do NOT depend on external CSVs.
"""

import os
import joblib
import pandas as pd
import numpy as np
import pytest
from sklearn.linear_model import Ridge
from src.mp021.data import create_pipeline


@pytest.fixture
def synthetic_training_data():
    return pd.DataFrame({
        "age": [25, 45, 60, 32, 50],
        "screen_hours": [4.0, 6.0, 8.0, 5.0, 7.5],
        "apps_installed": [100, 150, 200, 110, 175],
        "plan_gb_limit": [2.0, 3.0, 4.0, 2.5, 3.5],
        "video_minutes": [120.0, 180.0, 240.0, 140.0, 210.0],
        "wifi_hours": [6.0, 8.0, 10.0, 7.0, 9.0],
        "phone_tier": ["basic", "mid", "flagship", "mid", "basic"],
        "circle": ["Urban", "Semi-urban", "Rural", "Urban", "Rural"],
        "gb_per_day": [2.5, 3.8, 5.2, 3.1, 4.4]
    })


def test_pipeline_fit_and_predict(synthetic_training_data):
    """Verify that end-to-end ColumnTransformer + Regressor pipeline trains and predicts valid numbers."""
    features = ["age", "screen_hours", "apps_installed", "plan_gb_limit", "video_minutes", "wifi_hours", "phone_tier", "circle"]
    pipeline = create_pipeline(Ridge(alpha=1.0))
    pipeline.fit(synthetic_training_data[features], synthetic_training_data["gb_per_day"])

    predictions = pipeline.predict(synthetic_training_data[features])
    assert len(predictions) == len(synthetic_training_data)
    assert np.all(np.isfinite(predictions))


def test_pipeline_handles_unseen_categories(synthetic_training_data):
    """Verify that OneHotEncoder with handle_unknown='ignore' handles unknown categories gracefully."""
    features = ["age", "screen_hours", "apps_installed", "plan_gb_limit", "video_minutes", "wifi_hours", "phone_tier", "circle"]
    pipeline = create_pipeline(Ridge(alpha=1.0))
    pipeline.fit(synthetic_training_data[features], synthetic_training_data["gb_per_day"])

    novel_df = pd.DataFrame({
        "age": [30],
        "screen_hours": [5.0],
        "apps_installed": [120],
        "plan_gb_limit": [3.0],
        "video_minutes": [150.0],
        "wifi_hours": [6.0],
        "phone_tier": ["ultra_luxury_unseen"],  # unseen category
        "circle": ["Metropolis_unseen"]        # unseen category
    })
    preds = pipeline.predict(novel_df)
    assert len(preds) == 1
    assert np.isfinite(preds[0])


def test_champion_model_bundle_loading():
    """Verify that if models/model.joblib exists, it loads and predicts successfully."""
    model_path = "models/model.joblib"
    if os.path.exists(model_path):
        bundle = joblib.load(model_path)
        assert "pipeline" in bundle
        assert "screen_hours_median" in bundle
        pipeline = bundle["pipeline"]
        sample_input = pd.DataFrame([{
            "age": 35,
            "screen_hours": 5.0,
            "apps_installed": 120,
            "plan_gb_limit": 3.0,
            "video_minutes": 150.0,
            "wifi_hours": 7.0,
            "phone_tier": "mid",
            "circle": "Urban"
        }])
        pred = pipeline.predict(sample_input)
        assert len(pred) == 1
        assert float(pred[0]) > 0
