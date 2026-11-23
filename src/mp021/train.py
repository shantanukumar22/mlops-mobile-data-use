"""
Model training and MLflow tracking script for MP021 (Group G108).
Logs experiments to sqlite:///mlflow.db, registers v1 model, tags @champion,
and exports the model to models/model.joblib.
"""

import os
import hashlib
import joblib
import yaml
import pandas as pd
import numpy as np

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

from src.mp021.data import load_params, clean_dataframe, create_pipeline


def train_models():
    params = load_params()
    train_path = params["paths"]["train_data"]
    db_uri = params["paths"]["mlflow_tracking_uri"]
    model_output_path = params["paths"]["model_output"]
    reg_name = params["models"]["registered_model_name"]
    exp_name = params["models"]["experiment_name"]

    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)

    # 1. Compute SHA-256 fingerprint of original train.csv
    with open(train_path, "rb") as f:
        data_sha256 = hashlib.sha256(f.read()).hexdigest()
    print(f"[MLflow] Data SHA-256: {data_sha256}")

    # 2. Load and clean training data
    raw_train = pd.read_csv(train_path)
    train_clean, median_screen = clean_dataframe(raw_train, params=params)

    features = params["features"]["numeric"] + params["features"]["categorical"]
    target = params["features"]["target"]

    X = train_clean[features]
    y = train_clean[target]

    # 3. Configure MLflow tracking
    mlflow.set_tracking_uri(db_uri)
    mlflow.set_experiment(exp_name)
    client = MlflowClient()

    # 4. Define candidate models (3+ settings)
    candidates = [
        (
            "Ridge_alpha_1.0",
            Ridge(alpha=1.0),
            {"model_type": "Ridge", "alpha": 1.0}
        ),
        (
            "RandomForest_n100_d6",
            RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42),
            {"model_type": "RandomForest", "n_estimators": 100, "max_depth": 6}
        ),
        (
            "GradientBoosting_n100_d4",
            GradientBoostingRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42),
            {"model_type": "GradientBoosting", "n_estimators": 100, "max_depth": 4, "learning_rate": 0.1}
        ),
    ]

    best_mae = float("inf")
    best_run_id = None
    best_pipeline = None

    # 5-fold cross-validation
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for run_name, model_instance, model_params in candidates:
        pipeline = create_pipeline(model_instance, params)

        # Compute CV MAE
        cv_maes = []
        for train_idx, val_idx in kf.split(X):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
            pipe_clone = create_pipeline(model_instance, params)
            pipe_clone.fit(X_tr, y_tr)
            preds = pipe_clone.predict(X_val)
            cv_maes.append(mean_absolute_error(y_val, preds))

        mean_mae = float(np.mean(cv_maes))

        # Train on full training data
        pipeline.fit(X, y)

        with mlflow.start_run(run_name=run_name) as run:
            run_id = run.info.run_id
            print(f"[MLflow] Run: {run_name} | ID: {run_id} | CV MAE: {mean_mae:.4f}")

            # Log required parameter: data_sha256
            mlflow.log_param("data_sha256", data_sha256)
            mlflow.log_params(model_params)

            # Log required metric containing 'mae'
            mlflow.log_metric("cv_mae", mean_mae)
            mlflow.log_metric("train_mae", float(mean_absolute_error(y, pipeline.predict(X))))

            # Log model artifact with cloudpickle format
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                serialization_format="cloudpickle"
            )

            if mean_mae < best_mae:
                best_mae = mean_mae
                best_run_id = run_id
                best_pipeline = pipeline

    print(f"\n[MLflow] Best model run: {best_run_id} with CV MAE: {best_mae:.4f}")

    # Register best model as version 1
    model_uri = f"runs:/{best_run_id}/model"
    model_version = mlflow.register_model(model_uri=model_uri, name=reg_name)
    v1_version = str(model_version.version)
    print(f"[MLflow] Registered '{reg_name}' version {v1_version}")

    # Assign @champion alias
    client.set_registered_model_alias(reg_name, "champion", v1_version)
    print(f"[MLflow] Set alias 'champion' -> version {v1_version}")

    # Save champion model locally for FastAPI service
    joblib.dump({"pipeline": best_pipeline, "screen_hours_median": median_screen}, model_output_path)
    print(f"[Export] Saved champion model to {model_output_path}")

    return {
        "best_run_id": best_run_id,
        "best_mae": best_mae,
        "registered_model_name": reg_name,
        "champion_version": v1_version,
        "experiment_name": exp_name
    }


if __name__ == "__main__":
    train_models()
