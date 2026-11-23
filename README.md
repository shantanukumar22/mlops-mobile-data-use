# SCSE3040 MLOps Mini Project — Group G108

## Problem: MP021 — Mobile Data Use (Lucknow)

### Client
**Lucknow Telecom Circle Office**  
Predicting daily mobile data usage (`gb_per_day` in GB) to optimize cellular tower capacity planning and prevent dropped video calls in Lucknow.

---

### Group Details
- **Group ID:** G108
- **Problem ID:** MP021
- **Faculty:** Dr. Pulkit Dwivedi
- **Batch:** 11

| Enrolment No. | Name | GitHub Username | Role |
|---|---|---|---|
| **S24CSEU1000** | Asmita Srivastava | AsmitaSrivastava | Data Lead |
| **S24CSEU1041** | Shantanu Kumar | shantanukumar | Model Lead |
| **S24CSEU1039** | Prateek Narang | PRATEEKNARANG | Service Lead |
| **S24CSEU1020** | Aditya Ray | AdityaRay | Ops Lead |

---

### Project Architecture & Components
1. **Data Version Control (DVC):** Raw training and later data tracked with DVC hashes (`data/raw/*.dvc`), preventing large data files in Git while maintaining reproducibility.
2. **Data Pipeline & Quality Audit (`src/mp021/data.py`, `src/mp021/audit.py`, `src/mp021/features.py`):** Clean pipeline fixing unit mixup (Rural factor 1024), sentinel values (-999 in screen hours), phone tier spelling variations, and dropping leaking columns (`gb_from_monthly_bill`).
3. **MLflow Tracking & Registry (`src/mp021/train.py`):** Experiment tracking with SQLite backend (`sqlite:///mlflow.db`), logging SHA-256 data fingerprint (`data_sha256`), validation MAE, model versioning, and `@champion` tagging.
4. **Prediction API (`app/main.py`):** FastAPI microservice exposing `GET /health` and `POST /predict`, strictly validating schema rules (`apps_installed <= 350`, `screen_hours >= 0`) with 422 HTTP responses. Structured JSON logging to stdout.
5. **Testing & CI (`tests/`, `.github/workflows/ci.yml`):** Pytest test suite testing both data preprocessing and FastAPI endpoints via `TestClient`. Automated GitHub Actions workflow on every push.
6. **Containerization & Deployment (`Dockerfile`, `k8s/`):** Production Docker container (`mp021-api:1.0`), Kubernetes Deployment (`mp021-api`, 4 replicas) with liveness & readiness probes, and Kubernetes Service (`mp021-svc`).
7. **Monitoring & Retraining (`src/mp021/evaluate.py`):** Population Stability Index (PSI) drift detection, slice-based MAE by geographic circle, retrained v2 model, client 10% promotion rule check, and holdout batch predictions.

---

### Milestone 2: Experiment Tracking & Model Registry
- **Experiment Tracking:** Runs tracked to committed SQLite database `sqlite:///mlflow.db`.
- **Integrity Fingerprint:** SHA-256 hash of `data/raw/train.csv` (`a49ce7df...`) logged as `data_sha256` parameter in every run.
- **Candidate Regressors:** Evaluates Ridge, RandomForest, and GradientBoosting using 5-fold cross-validation.
- **Evaluation Metric:** Mean Absolute Error (`cv_mae`).
- **Registry & Champion:** Best model registered into MLflow Model Registry as `mp021-mobile-data-regressor` (Version 1) and tagged with alias `@champion`.
- **Artifact Export:** Exported champion pipeline and preprocessing state to `models/model.joblib`.

---

### Quickstart

#### 1. Setup Environment
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

#### 2. Run Data Audit & Tests
```bash
python3 -m src.mp021.audit
pytest tests/ -v
```

#### 3. Run Training & MLflow Tracking
```bash
python3 -m src.mp021.train
```

#### 4. Run Monitoring, Retraining & Holdout Predictions
```bash
python3 -m src.mp021.evaluate
```

#### 5. Run API Service Locally
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
