"""
FastAPI Prediction Service for MP021 (Lucknow Telecom Circle Office).
Exposes GET /health and POST /predict with Pydantic validation rules and structured JSON logging.
"""

import os
import json
import time
import logging
import joblib
import pandas as pd
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

# Setup JSON logging to stdout
class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_obj = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
        }
        if hasattr(record, "extra_data") and isinstance(record.extra_data, dict):
            log_obj.update(record.extra_data)
        return json.dumps(log_obj)


logger = logging.getLogger("mp021_service")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)

# Global model state
MODEL_BUNDLE = None
MODEL_PATH = os.environ.get("MODEL_PATH", "models/model.joblib")


def load_model():
    global MODEL_BUNDLE
    if os.path.exists(MODEL_PATH):
        MODEL_BUNDLE = joblib.load(MODEL_PATH)
        logger.info(f"Loaded champion model from {MODEL_PATH}")
    else:
        logger.warning(f"Model file not found at {MODEL_PATH}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="MP021 Mobile Data Usage Prediction Service",
    description="Lucknow Telecom Circle Office - Predict daily customer mobile data usage",
    version="1.0.0",
    lifespan=lifespan
)


class PredictionRequest(BaseModel):
    """
    Request schema with the client's mandatory validation rules:
    1. apps_installed above 350 is rejected (HTTP 422).
    2. screen_hours below 0 is rejected (HTTP 422).
    """
    age: int = Field(..., ge=1, le=120, description="Customer age in years")
    screen_hours: float = Field(..., ge=0.0, description="Screen hours (must be >= 0)")
    apps_installed: int = Field(..., ge=0, le=350, description="Apps installed (must be <= 350)")
    plan_gb_limit: float = Field(..., gt=0.0, description="Daily data limit of the plan in GB")
    video_minutes: float = Field(..., ge=0.0, description="Video watched in minutes")
    wifi_hours: float = Field(..., ge=0.0, description="Time on Wi-Fi in hours")
    phone_tier: str = Field(..., description="Phone tier: basic, mid, or flagship")
    circle: str = Field(..., description="Area type: Urban, Semi-urban, Rural")


class PredictionResponse(BaseModel):
    prediction: float
    unit: str = "GB"
    model_version: str = "champion"


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    """Health probe endpoint required for Kubernetes readiness and liveness checks."""
    return {"status": "ok", "service": "mp021-api", "version": "1.0.0"}


@app.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
def predict(request: PredictionRequest):
    """
    Predicts mobile data used in the day (gb_per_day) in GB.
    """
    start_time = time.time()
    global MODEL_BUNDLE
    if MODEL_BUNDLE is None:
        load_model()

    if MODEL_BUNDLE is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded."
        )

    pipeline = MODEL_BUNDLE["pipeline"]

    record = {
        "age": request.age,
        "screen_hours": request.screen_hours,
        "apps_installed": request.apps_installed,
        "plan_gb_limit": request.plan_gb_limit,
        "video_minutes": request.video_minutes,
        "wifi_hours": request.wifi_hours,
        "phone_tier": str(request.phone_tier).strip().lower(),
        "circle": request.circle.strip()
    }

    tier_map = {"bas.": "basic", "fla.": "flagship", "mid.": "mid"}
    record["phone_tier"] = tier_map.get(record["phone_tier"], record["phone_tier"])

    df = pd.DataFrame([record])
    prediction_val = float(pipeline.predict(df)[0])
    latency_ms = round((time.time() - start_time) * 1000, 2)

    logger.info(
        "Prediction served successfully",
        extra={
            "extra_data": {
                "endpoint": "/predict",
                "circle": request.circle,
                "phone_tier": record["phone_tier"],
                "prediction_gb": round(prediction_val, 4),
                "latency_ms": latency_ms
            }
        }
    )

    return PredictionResponse(
        prediction=round(prediction_val, 4),
        unit="GB",
        model_version="champion"
    )
