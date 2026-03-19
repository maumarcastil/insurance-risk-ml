#!/usr/bin/env python3
"""
FastAPI service for real-time risk scoring.

Madurito - Insurance Risk ML

Usage:
    uvicorn src.serving.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from prometheus_client import Counter, Histogram, generate_latest, REGISTRY
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ----------------------------
# Prometheus Metrics
# ----------------------------
REQUESTS = Counter("risk_scoring_requests_total", "Total number of scoring requests")
REQUEST_LATENCY = Histogram("risk_scoring_request_latency_seconds", "Scoring request latency")
ERRORS = Counter("risk_scoring_errors_total", "Total number of errors")
MODEL_LOADED = Counter("model_loaded_total", "Model loaded successfully")

# ----------------------------
# FastAPI App
# ----------------------------
app = FastAPI(
    title="Insurance Risk Scoring API",
    description="Predictive risk scoring for insurance underwriting",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LoggingMiddleware(BaseHTTPMiddleware):
    """Log all requests."""

    async def dispatch(self, request: Request, call_next):
        start_time = datetime.utcnow()
        response = await call_next(request)
        process_time = (datetime.utcnow() - start_time).total_seconds()
        logger.info(
            f"{request.method} {request.url.path} "
            f"status={response.status_code} duration={process_time:.4f}s"
        )
        return response


app.add_middleware(LoggingMiddleware)


# ----------------------------
# Pydantic Models
# ----------------------------
class ScoringRequest(BaseModel):
    """Request body for single or batch scoring."""

    customer_id: str = Field(..., description="Unique customer identifier")
    policy_id: Optional[str] = Field(None, description="Policy identifier (optional)")
    product_type: str = Field(..., description="Insurance product: auto, vida, salud, propiedad")
    features: Dict[str, Any] = Field(..., description="Feature dictionary (name -> value)")

    @validator("product_type")
    def validate_product_type(cls, v):
        allowed = ["auto", "vida", "salud", "propiedad", "accidentes", "rcivil"]
        if v.lower() not in allowed:
            raise ValueError(f"product_type must be one of {allowed}")
        return v.lower()


class BatchScoringRequest(BaseModel):
    """Batch scoring request."""

    requests: List[ScoringRequest] = Field(..., min_items=1, max_items=100)
    model_name: Optional[str] = Field(None, description="Override model name")


class ScoringResponse(BaseModel):
    """Response body for scoring."""

    customer_id: str
    policy_id: Optional[str]
    product_type: str
    risk_score: float = Field(..., ge=0, le=1000, description="Normalized risk score 0-1000")
    risk_tier: str = Field(..., description="Bajo, Medio, Alto (based on score)")
    probability: float = Field(..., ge=0, le=1, description="Predicted probability of claim")
    explanation: Optional[Dict[str, float]] = Field(None, description="Top feature contributions")
    model_version: str
    timestamp: datetime

    @validator("risk_tier")
    def assign_risk_tier(cls, v, values):
        score = values.get("risk_score")
        if score is not None:
            if score < 400:
                return "Bajo"
            elif score < 700:
                return "Medio"
            else:
                return "Alto"
        return v


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str]
    uptime_seconds: float


# ----------------------------
# Model Loader
# ----------------------------
class ModelRegistry:
    """Singleton for managing loaded models."""

    _instance = None
    models: Dict[str, Any] = {}
    metadata: Dict[str, Dict] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load_model(self, model_name: str, model_path: Optional[str] = None) -> None:
        """Load a model from disk or MLflow."""
        if model_name in self.models:
            logger.info(f"Model {model_name} already loaded")
            return

        if model_path is None:
            # Default location
            model_path = f"models/artifacts/{model_name}.pkl"

        model_file = Path(model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_file}")

        logger.info(f"Loading model from {model_file}")
        model = joblib.load(model_file)
        self.models[model_name] = model

        # Store metadata
        self.metadata[model_name] = {
            "path": str(model_file),
            "loaded_at": datetime.utcnow().isoformat(),
            "version": model_file.stem,
        }

        MODEL_LOADED.inc()
        logger.info(f"Model {model_name} loaded successfully")

    def get_model(self, model_name: str) -> Any:
        if model_name not in self.models:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Model {model_name} not loaded",
            )
        return self.models[model_name]

    def list_models(self) -> List[str]:
        return list(self.models.keys())


# Initialize registry
registry = ModelRegistry()

# Load default model on startup
DEFAULT_MODEL = os.getenv("MODEL_NAME", "auto_risk_score")
MODEL_VERSION = os.getenv("MODEL_VERSION", "latest")


@app.on_event("startup")
async def startup_event():
    """Load models on startup."""
    try:
        registry.load_model(DEFAULT_MODEL)
        logger.info(f"Default model loaded: {DEFAULT_MODEL}")
    except Exception as e:
        logger.error(f"Failed to load model on startup: {e}")


# ----------------------------
# Dependencies
# ----------------------------
def get_model():
    """FastAPI dependency to get model."""
    return registry.get_model(DEFAULT_MODEL)


# ----------------------------
# Endpoints
# ----------------------------
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    uptime = (datetime.utcnow() - datetime.fromtimestamp(0)).total_seconds()
    return HealthResponse(
        status="healthy" if registry.models else "degraded",
        model_loaded=bool(registry.models),
        model_version=registry.metadata.get(DEFAULT_MODEL, {}).get("version"),
        uptime_seconds=uptime,
    )


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return generate_latest(REGISTRY)


@app.get("/models")
async def list_available_models():
    """List all loaded models."""
    return {"models": registry.list_models()}


@app.post("/score", response_model=ScoringResponse)
async def score_request(request: ScoringRequest, model=Depends(get_model)):
    """Score a single risk profile."""
    REQUESTS.inc()
    start_time = datetime.utcnow()

    try:
        # Convert features to DataFrame
        feature_df = pd.DataFrame([request.features])

        # Ensure all expected features are present (missing -> NaN)
        # In production, you'd validate against model's expected feature list
        # expected_features = model.get_booster().feature_names
        # for feat in expected_features:
        #     if feat not in feature_df.columns:
        #         feature_df[feat] = np.nan

        # Predict
        proba = model.predict_proba(feature_df)[:, 1][0]
        score = int(proba * 1000)  # normalize 0-1000

        # Assign tier
        if score < 400:
            tier = "Bajo"
        elif score < 700:
            tier = "Medio"
        else:
            tier = "Alto"

        # Calculate latency
        latency = (datetime.utcnow() - start_time).total_seconds()
        REQUEST_LATENCY.observe(latency)

        return ScoringResponse(
            customer_id=request.customer_id,
            policy_id=request.policy_id,
            product_type=request.product_type,
            risk_score=score,
            risk_tier=tier,
            probability=float(proba),
            model_version=MODEL_VERSION,
            timestamp=datetime.utcnow(),
        )
    except Exception as e:
        ERRORS.inc()
        logger.exception("Scoring error")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )


@app.post("/score/batch")
async def score_batch(request: BatchScoringRequest, model=Depends(get_model)):
    """Batch score multiple profiles."""
    REQUESTS.inc()
    start_time = datetime.utcnow()

    try:
        results = []
        for req in request.requests:
            feature_df = pd.DataFrame([req.features])
            proba = model.predict_proba(feature_df)[:, 1][0]
            score = int(proba * 1000)

            if score < 400:
                tier = "Bajo"
            elif score < 700:
                tier = "Medio"
            else:
                tier = "Alto"

            results.append(
                ScoringResponse(
                    customer_id=req.customer_id,
                    policy_id=req.policy_id,
                    product_type=req.product_type,
                    risk_score=score,
                    risk_tier=tier,
                    probability=float(proba),
                    model_version=MODEL_VERSION,
                    timestamp=datetime.utcnow(),
                )
            )

        latency = (datetime.utcnow() - start_time).total_seconds()
        REQUEST_LATENCY.observe(latency)

        return {"batch_size": len(results), "results": results}
    except Exception as e:
        ERRORS.inc()
        logger.exception("Batch scoring error")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )


@app.get("/explain/{customer_id}")
async def explain_score(customer_id: str, features: Dict[str, Any], model=Depends(get_model)):
    """Explain a prediction using SHAP or feature contributions."""
    try:
        feature_df = pd.DataFrame([features])

        # SHAP explanation (if available)
        try:
            import shap
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(feature_df)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # binary classification positive class

            contributions = dict(zip(feature_df.columns, shap_values[0]))

            # Top 5 features
            sorted_contrib = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
            top_features = {k: float(v) for k, v in sorted_contrib}

            return {
                "customer_id": customer_id,
                "explanation": top_features,
                "base_value": float(explainer.expected_value) if hasattr(explainer, "expected_value") else None,
            }
        except ImportError:
            # Fallback: simply show feature values and model coefficients (linear models)
            if hasattr(model, "coef_"):
                contributions = dict(zip(feature_df.columns, model.coef_[0] * feature_df.values[0]))
                return {"customer_id": customer_id, "explanation": contributions}
            else:
                raise HTTPException(
                    status_code=status.HTTP_501_NOT_IMPLEMENTED,
                    detail="Explainability not available for this model type",
                )
    except Exception as e:
        logger.exception("Explain error")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )


@app.post("/reload")
async def reload_model(model_name: str = DEFAULT_MODEL):
    """Reload model from disk (for updates)."""
    try:
        registry.load_model(model_name)
        return {"status": "reloaded", "model": model_name, "timestamp": datetime.utcnow()}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return {"error": exc.detail, "status_code": exc.status_code}


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception")
    return {"error": "Internal server error", "status_code": 500}


# ----------------------------
# Main (for local testing)
# ----------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.serving.api:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", 8000)),
        reload=os.getenv("API_RELOAD", "false").lower() == "true",
    )
