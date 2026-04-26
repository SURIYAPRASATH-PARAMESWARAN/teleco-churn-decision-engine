"""
api/app.py — FastAPI serving layer for the Retention Engine.

Endpoints:
  GET  /health          — liveness check
  POST /predict         — score one customer → churn_prob, CLV, offer, expected_profit
  POST /score-batch     — score up to 1,000 customers → ranked action list

Model loading:
  Loads models/churn_model.pkl — a dict {"preprocessor": ..., "model": ...}
  saved by src/03_churn_model.py after running the full pipeline.

Usage:
  # 1. Run full pipeline first
  python run_pipeline.py

  # 2. Start API locally
  uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload

  # 3. Or via Docker
  docker build -t retention-api .
  docker run -p 8000:8000 -v $(pwd)/models:/app/models retention-api

  # 4. Interactive docs
  http://localhost:8000/docs
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("retention-api")

# ── Constants ──────────────────────────────────────────────────────────────────
MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))

# Mirrors config.py business assumptions
MARGIN_RATE     = 0.70
DISCOUNT_RATE   = 0.12
MONTHS_PER_YEAR = 12

OFFER_COSTS = {"email": 1.0, "discount": 10.0, "call": 15.0}

OFFER_EFFECTIVENESS    = {"email": 0.12, "discount": 0.28, "call": 0.42}
SEGMENT_RECEPTIVITY    = {"new": 0.80, "standard": 1.00, "high_value": 1.15, "loyal": 1.25}
RETENTION_EFFECTIVENESS = {"email": 0.20, "discount": 0.38, "call": 0.52}

SERVICE_COLS    = ["PhoneService","MultipleLines","InternetService","OnlineSecurity",
                   "OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"]
ENGAGEMENT_COLS = ["OnlineSecurity","TechSupport","StreamingTV","StreamingMovies"]


# ── Model store ────────────────────────────────────────────────────────────────
class ModelStore:
    preprocessor: Any   = None
    model: Any          = None
    startup_error: Optional[str] = None


store = ModelStore()


# ── Business logic (mirrors src/ pipeline) ─────────────────────────────────────
def _engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_tenure"]       = np.log1p(df["tenure"])
    df["tenure_bucket"]    = pd.cut(df["tenure"], bins=[0,12,24,48,72],
                                    labels=["0-1yr","1-2yr","2-4yr","4-6yr"], right=True)
    df["service_count"]    = df[SERVICE_COLS].apply(lambda r: (r != "No").sum(), axis=1)
    df["engagement_depth"] = df[ENGAGEMENT_COLS].apply(lambda r: (r == "Yes").sum(), axis=1)
    df["billing_pressure"] = df["MonthlyCharges"] / (df["tenure"] + 1)
    df["charges_ratio"]    = df["MonthlyCharges"] / (df["TotalCharges"] / (df["tenure"] + 1) + 1)
    df["is_month_to_month"]      = (df["Contract"] == "Month-to-month").astype(int)
    df["is_two_year"]            = (df["Contract"] == "Two year").astype(int)
    df["uses_electronic_check"]  = (df["PaymentMethod"] == "Electronic check").astype(int)
    df["has_paperless_billing"]  = (df["PaperlessBilling"] == "Yes").astype(int)
    df["mtm_x_highcharge"]       = df["is_month_to_month"] * (df["MonthlyCharges"] > 70).astype(int)
    df["tenure_x_services"]      = df["log_tenure"] * df["service_count"]
    return df


def _compute_clv(monthly_charges: float, churn_prob: float) -> float:
    monthly_discount   = (1 + DISCOUNT_RATE) ** (1 / MONTHS_PER_YEAR) - 1
    monthly_churn_rate = max(churn_prob / MONTHS_PER_YEAR, 1e-4)
    expected_months    = 1.0 / (monthly_churn_rate + monthly_discount)
    return round(monthly_charges * MARGIN_RATE * expected_months, 2)


def _assign_segment(tenure: int, monthly_charges: float) -> str:
    if tenure < 12:
        return "new"
    if tenure > 48:
        return "loyal"
    if monthly_charges > 80:
        return "high_value"
    return "standard"


def _assign_offer(churn_prob: float, clv: float) -> str:
    if churn_prob >= 0.65 and clv >= 400:
        return "call"
    if churn_prob >= 0.40:
        return "discount"
    return "email"


def _compute_uplift(churn_prob: float, offer: str, segment: str) -> float:
    effectiveness = OFFER_EFFECTIVENESS[offer]
    receptivity   = SEGMENT_RECEPTIVITY[segment]
    churn_treated = churn_prob * (1 - effectiveness * receptivity)
    return float(np.clip(churn_prob - churn_treated, 0, 1))


def _full_decision(churn_prob: float, monthly_charges: float,
                   tenure: int) -> Dict[str, Any]:
    clv     = _compute_clv(monthly_charges, churn_prob)
    segment = _assign_segment(tenure, monthly_charges)
    offer   = _assign_offer(churn_prob, clv)
    uplift  = _compute_uplift(churn_prob, offer, segment)
    ret_eff = RETENTION_EFFECTIVENESS[offer]
    cost    = OFFER_COSTS[offer]
    exp_profit = round(uplift * clv * ret_eff - cost, 2)
    return {
        "clv":              clv,
        "segment":          segment,
        "recommended_offer": offer,
        "offer_cost":       cost,
        "uplift":           round(uplift, 4),
        "expected_profit":  exp_profit,
    }


# ── Lifespan ───────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Loading model from %s ...", MODELS_DIR)
    try:
        model_path = MODELS_DIR / "churn_model.pkl"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}. "
                "Run `python run_pipeline.py` first."
            )
        artefact         = joblib.load(model_path)
        store.preprocessor = artefact["preprocessor"]
        store.model        = artefact["model"]
        log.info("Model loaded. API ready ✓")
    except Exception as e:
        store.startup_error = str(e)
        log.error("Model loading failed: %s", e)
        log.warning("API starting in DEGRADED mode")
    yield
    log.info("Shutting down retention-api")


# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Retention Engine API",
    description=(
        "REST API for the Profit-Optimised Customer Retention Engine. "
        "Returns churn probability, CLV, recommended offer, and expected profit per customer."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Schemas ────────────────────────────────────────────────────────────────────
class CustomerRecord(BaseModel):
    customerID:       str   = Field(..., description="Customer identifier")
    tenure:           int   = Field(..., ge=0,  description="Months with company")
    MonthlyCharges:   float = Field(..., ge=0,  description="Monthly bill (£)")
    TotalCharges:     float = Field(..., ge=0,  description="Cumulative charges (£)")
    Contract:         str   = Field(..., description="Month-to-month | One year | Two year")
    PaymentMethod:    str   = Field(..., description="Payment method")
    InternetService:  str   = Field(..., description="DSL | Fiber optic | No")
    PhoneService:     str   = Field(default="Yes")
    MultipleLines:    str   = Field(default="No")
    OnlineSecurity:   str   = Field(default="No")
    OnlineBackup:     str   = Field(default="No")
    DeviceProtection: str   = Field(default="No")
    TechSupport:      str   = Field(default="No")
    StreamingTV:      str   = Field(default="No")
    StreamingMovies:  str   = Field(default="No")
    PaperlessBilling: str   = Field(default="Yes")
    gender:           str   = Field(default="Male")
    SeniorCitizen:    int   = Field(default=0)
    Partner:          str   = Field(default="No")
    Dependents:       str   = Field(default="No")

    model_config = {"json_schema_extra": {"example": {
        "customerID": "7590-VHVEG",
        "tenure": 1, "MonthlyCharges": 29.85, "TotalCharges": 29.85,
        "Contract": "Month-to-month", "PaymentMethod": "Electronic check",
        "InternetService": "DSL", "PhoneService": "No", "MultipleLines": "No phone service",
        "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No",
        "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
        "PaperlessBilling": "Yes", "gender": "Female", "SeniorCitizen": 0,
        "Partner": "Yes", "Dependents": "No",
    }}}


class PredictResponse(BaseModel):
    customerID:        str
    churn_prob:        float
    churn_risk:        str       # HIGH / MEDIUM / LOW
    clv:               float
    segment:           str
    recommended_offer: str
    offer_cost:        float
    uplift:            float
    expected_profit:   float
    action:            str       # CONTACT / MONITOR / IGNORE
    latency_ms:        float


class BatchRequest(BaseModel):
    customers: List[CustomerRecord] = Field(..., max_length=1000)


class BatchResponse(BaseModel):
    count:      int
    results:    List[Dict[str, Any]]
    latency_ms: float


class HealthResponse(BaseModel):
    status:       str
    model_loaded: bool
    error:        Optional[str] = None


# ── Helpers ────────────────────────────────────────────────────────────────────
def _churn_risk(prob: float) -> str:
    if prob >= 0.65: return "HIGH"
    if prob >= 0.40: return "MEDIUM"
    return "LOW"

def _action(prob: float, exp_profit: float) -> str:
    if prob >= 0.40 and exp_profit > 0: return "CONTACT"
    if prob >= 0.40:                    return "MONITOR"
    return "IGNORE"

def _score_df(df: pd.DataFrame) -> np.ndarray:
    df_feat = _engineer(df)
    X       = df_feat.drop(columns=["customerID"], errors="ignore")
    X_t     = store.preprocessor.transform(X)
    return store.model.predict_proba(X_t)[:, 1]


# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health():
    return HealthResponse(
        status="degraded" if store.startup_error else "ok",
        model_loaded=store.model is not None,
        error=store.startup_error,
    )


@app.post("/predict", response_model=PredictResponse, tags=["scoring"])
def predict(customer: CustomerRecord):
    """
    Score a single customer.

    Returns churn probability, CLV, recommended offer (email / discount / call),
    expected profit from the intervention, and an action flag (CONTACT / MONITOR / IGNORE).
    """
    if store.model is None:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {store.startup_error}")

    t0  = time.perf_counter()
    df  = pd.DataFrame([customer.model_dump()])
    prob = float(_score_df(df)[0])

    decision = _full_decision(prob, customer.MonthlyCharges, customer.tenure)
    latency  = (time.perf_counter() - t0) * 1000

    return PredictResponse(
        customerID        = customer.customerID,
        churn_prob        = round(prob, 4),
        churn_risk        = _churn_risk(prob),
        latency_ms        = round(latency, 2),
        action            = _action(prob, decision["expected_profit"]),
        **decision,
    )


@app.post("/score-batch", response_model=BatchResponse, tags=["scoring"])
def score_batch(req: BatchRequest):
    """
    Score up to 1,000 customers in one call.

    Returns results ranked by expected_profit descending —
    ready to use as a prioritised action list for the retention team.
    """
    if store.model is None:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {store.startup_error}")

    t0  = time.perf_counter()
    df  = pd.DataFrame([c.model_dump() for c in req.customers])
    probs = _score_df(df)

    results = []
    for i, (prob, customer) in enumerate(zip(probs, req.customers)):
        prob = float(prob)
        decision = _full_decision(prob, customer.MonthlyCharges, customer.tenure)
        results.append({
            "customerID":        customer.customerID,
            "churn_prob":        round(prob, 4),
            "churn_risk":        _churn_risk(prob),
            "action":            _action(prob, decision["expected_profit"]),
            **decision,
        })

    results.sort(key=lambda r: r["expected_profit"], reverse=True)
    latency = (time.perf_counter() - t0) * 1000

    return BatchResponse(count=len(results), results=results, latency_ms=round(latency, 2))


# ── Global exception handler ───────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    log.error("Unhandled exception: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)},
    )