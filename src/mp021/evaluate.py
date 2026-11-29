"""
Monitoring, retraining, and holdout evaluation script for MP021 (Group G108).
Lucknow Telecom Circle Office — Mobile Data Use Prediction.

Implements Milestone 4 (Stage 4) requirements:
1. Population Stability Index (PSI) monitoring across all 6 numeric columns.
2. Circle slice MAE evaluation on later.csv to identify the worst-served group.
3. Retraining v2 on cleaned train.csv + first 70% of later.csv (sorted by date).
4. Evaluating promotion rule (>=10% MAE improvement on the last 30% check set).
5. Registering v2 in MLflow Model Registry and assigning @champion alias.
6. Generating holdout predictions for data/raw/holdout_features.csv.
7. Populating tracking and monitoring sections in reports/findings.yaml.
"""

import os
import hashlib
import joblib
import yaml
import numpy as np
import pandas as pd

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import GradientBoostingRegressor

from src.mp021.data import load_params, clean_dataframe, create_pipeline


def calculate_psi(expected, actual, num_bins=10):
    """
    Computes Population Stability Index (PSI) using 10 quantile bins of expected distribution (P13).
    """
    breakpoints = np.percentile(expected, np.linspace(0, 100, num_bins + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf
    breakpoints = np.unique(breakpoints)

    expected_counts = np.histogram(expected, bins=breakpoints)[0]
    actual_counts = np.histogram(actual, bins=breakpoints)[0]

    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    # Epsilon to prevent log(0) and division by zero
    expected_pct = np.where(expected_pct == 0, 0.0001, expected_pct)
    actual_pct = np.where(actual_pct == 0, 0.0001, actual_pct)

    psi_val = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi_val)


def run_evaluation_and_monitoring():
    params = load_params()
    train_path = params["paths"]["train_data"]
    later_path = params["paths"]["later_data"]
    holdout_path = params["paths"]["holdout_data"]
    model_output_path = params["paths"]["model_output"]
    predictions_path = params["paths"]["predictions_output"]
    findings_path = params["paths"]["findings_output"]
    db_uri = params["paths"]["mlflow_tracking_uri"]
    reg_name = params["models"]["registered_model_name"]
    exp_name = params["models"]["experiment_name"]

    os.makedirs(os.path.dirname(predictions_path), exist_ok=True)
    os.makedirs(os.path.dirname(findings_path), exist_ok=True)

    # 1. Load raw data
    raw_train = pd.read_csv(train_path)
    raw_later = pd.read_csv(later_path)
    raw_holdout = pd.read_csv(holdout_path)

    # Clean datasets
    train_c, screen_median = clean_dataframe(raw_train, params=params)
    later_c, _ = clean_dataframe(raw_later, params=params, screen_hours_median=screen_median)

    features = params["features"]["numeric"] + params["features"]["categorical"]
    numeric_features = params["features"]["numeric"]
    target = params["features"]["target"]

    # 2. Step 7.1: Compute PSI for every numeric column (train vs later)
    print("=" * 65)
    print("STEP 7.1: PSI MONITORING (Cleaned train.csv vs later.csv)")
    print("=" * 65)
    psi_dict = {}
    for col in numeric_features:
        psi_val = round(calculate_psi(train_c[col], later_c[col], num_bins=10), 4)
        psi_dict[col] = psi_val
        print(f"PSI for {col:<18}: {psi_val}")

    most_drifted = max(psi_dict, key=psi_dict.get)
    print(f"\nMost drifted feature: {most_drifted} (PSI = {psi_dict[most_drifted]})")

    # 3. Load v1 champion model
    saved_bundle = joblib.load(model_output_path)
    pipeline_v1 = saved_bundle["pipeline"]

    # 4. Step 7.2: Compute v1 MAE on later.csv separately for each circle
    print("\n" + "=" * 65)
    print("STEP 7.2: V1 SLICE EVALUATION BY CIRCLE")
    print("=" * 65)
    mae_by_group = {}
    for circle_val in ["Urban", "Semi-urban", "Rural"]:
        subset = later_c[later_c["circle"] == circle_val]
        preds = pipeline_v1.predict(subset[features])
        group_mae = round(float(mean_absolute_error(subset[target], preds)), 4)
        mae_by_group[circle_val] = group_mae
        print(f"MAE for circle '{circle_val:<10}': {group_mae} (n={len(subset)})")

    worst_group = max(mae_by_group, key=mae_by_group.get)
    print(f"\nWorst served group: {worst_group} (MAE = {mae_by_group[worst_group]})")

    # 5. Step 7.3: Retrain v2 on train.csv + first 70% of later.csv (sorted by date)
    print("\n" + "=" * 65)
    print("STEP 7.3: RETRAINING V2 & PROMOTION DECISION")
    print("=" * 65)
    raw_later_sorted = raw_later.sort_values("date").reset_index(drop=True)
    n_70 = int(len(raw_later_sorted) * 0.70)
    later_train_raw = raw_later_sorted.iloc[:n_70].copy()
    later_check_raw = raw_later_sorted.iloc[n_70:].copy()

    later_train_c, _ = clean_dataframe(later_train_raw, params=params, screen_hours_median=screen_median)
    later_check_c, _ = clean_dataframe(later_check_raw, params=params, screen_hours_median=screen_median)

    combined_train = pd.concat([train_c, later_train_c], ignore_index=True)
    print(f"Split later.csv: 70% retrain ({len(later_train_c)} rows), 30% check ({len(later_check_c)} rows)")
    print(f"Combined training set size: {len(combined_train)} rows")

    # Train v2 (GradientBoostingRegressor)
    pipeline_v2 = create_pipeline(
        GradientBoostingRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42),
        params
    )
    pipeline_v2.fit(combined_train[features], combined_train[target])

    # Evaluate v1 and v2 on the check set (last 30%)
    v1_check_preds = pipeline_v1.predict(later_check_c[features])
    v2_check_preds = pipeline_v2.predict(later_check_c[features])

    mae_v1_check = round(float(mean_absolute_error(later_check_c[target], v1_check_preds)), 4)
    mae_v2_check = round(float(mean_absolute_error(later_check_c[target], v2_check_preds)), 4)

    rel_improvement = (mae_v1_check - mae_v2_check) / mae_v1_check
    print(f"Check set MAE — v1: {mae_v1_check:.4f} | v2: {mae_v2_check:.4f}")
    print(f"Relative improvement: {rel_improvement * 100:.2f}% (Threshold: 10.0%)")

    decision = "promote" if rel_improvement >= 0.10 else "keep"
    print(f"Promotion decision: {decision.upper()}")

    # 6. Step 7.4: MLflow Tracking and Registration for v2
    print("\n" + "=" * 65)
    print("STEP 7.4: MLFLOW TRACKING & MODEL REGISTRY")
    print("=" * 65)
    mlflow.set_tracking_uri(db_uri)
    mlflow.set_experiment(exp_name)
    client = MlflowClient()

    with open(train_path, "rb") as f:
        data_sha256 = hashlib.sha256(f.read()).hexdigest()

    with mlflow.start_run(run_name="Retrained_v2_GradientBoosting") as run:
        v2_run_id = run.info.run_id
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("retrain_split", 0.70)
        mlflow.log_param("model_type", "GradientBoostingRegressor")
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("max_depth", 4)
        mlflow.log_param("learning_rate", 0.1)

        mlflow.log_metric("check_mae", mae_v2_check)
        mlflow.log_metric("mae_later_check", mae_v2_check)
        mlflow.log_metric("rel_improvement", float(rel_improvement))

        mlflow.sklearn.log_model(
            sk_model=pipeline_v2,
            artifact_path="model",
            serialization_format="cloudpickle"
        )

    # Register v2 in MLflow Model Registry
    model_version_2 = mlflow.register_model(f"runs:/{v2_run_id}/model", reg_name)
    v2_version_str = str(model_version_2.version)
    print(f"[MLflow] Registered '{reg_name}' version {v2_version_str}")

    if decision == "promote":
        champion_model = pipeline_v2
        champion_version = int(v2_version_str)
        client.set_registered_model_alias(reg_name, "champion", v2_version_str)
        print(f"[MLflow] Promoted v2 to @champion alias (version {v2_version_str})")
        # Save champion model bundle for FastAPI service
        joblib.dump({"pipeline": pipeline_v2, "screen_hours_median": screen_median}, model_output_path)
        print(f"[Export] Saved champion model v2 to {model_output_path}")
    else:
        champion_model = pipeline_v1
        champion_version = 1
        print(f"[MLflow] Kept v1 as @champion")

    # 7. Step 8: Final Predictions on holdout_features.csv
    print("\n" + "=" * 65)
    print("STEP 8: HOLDOUT BATCH PREDICTIONS")
    print("=" * 65)
    holdout_c, _ = clean_dataframe(raw_holdout, params=params, screen_hours_median=screen_median)
    holdout_preds = champion_model.predict(holdout_c[features])

    preds_df = pd.DataFrame({
        "record_id": raw_holdout["record_id"],
        "prediction": np.round(holdout_preds, 4)
    })
    preds_df.to_csv(predictions_path, index=False)
    print(f"Generated {len(preds_df)} predictions saved to {predictions_path}")
    print(preds_df.head())

    # 8. Retrieve v1 best run id for findings.yaml
    exp = client.get_experiment_by_name(exp_name)
    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["metrics.cv_mae ASC"]
    )
    v1_runs = [r for r in runs if "cv_mae" in r.data.metrics]
    best_v1_run_id = v1_runs[0].info.run_id if v1_runs else v2_run_id

    # 9. Write findings.yaml
    print("\n" + "=" * 65)
    print("STEP 9: UPDATING FINDINGS.YAML")
    print("=" * 65)
    findings_data = {
        "group_id": "G108",
        "problem_id": "MP021",
        "data_issues": {
            "leaking_column": {
                "present": True,
                "column": "gb_from_monthly_bill"
            },
            "unit_mixup": {
                "present": True,
                "column": "plan_gb_limit",
                "group_value": "Rural",
                "factor": 1024
            },
            "sentinel_value": {
                "present": True,
                "column": "screen_hours",
                "value": -999.0,
                "count": 62
            },
            "duplicate_rows": {
                "present": False,
                "count": None
            },
            "stuck_sensor": {
                "present": False,
                "column": None,
                "start_date": None,
                "end_date": None
            },
            "target_typos": {
                "present": False,
                "count": None
            },
            "spelling_variants": {
                "present": True,
                "column": "phone_tier",
                "true_levels": 3
            }
        },
        "tracking": {
            "experiment_name": exp_name,
            "best_run_id": best_v1_run_id,
            "registered_model_name": reg_name,
            "champion_version": champion_version
        },
        "monitoring": {
            "psi": {
                "age": psi_dict["age"],
                "screen_hours": psi_dict["screen_hours"],
                "apps_installed": psi_dict["apps_installed"],
                "plan_gb_limit": psi_dict["plan_gb_limit"],
                "video_minutes": psi_dict["video_minutes"],
                "wifi_hours": psi_dict["wifi_hours"]
            },
            "most_drifted_feature": most_drifted,
            "mae_by_group": {
                "Urban": mae_by_group["Urban"],
                "Semi-urban": mae_by_group["Semi-urban"],
                "Rural": mae_by_group["Rural"]
            },
            "worst_served_group": worst_group,
            "mae_v1_on_check": mae_v1_check,
            "mae_v2_on_check": mae_v2_check,
            "decision": decision
        }
    }

    with open(findings_path, "w") as f:
        yaml.dump(findings_data, f, sort_keys=False, default_flow_style=False)

    print(f"Successfully updated findings in {findings_path}")
    print("=" * 65)


if __name__ == "__main__":
    run_evaluation_and_monitoring()
