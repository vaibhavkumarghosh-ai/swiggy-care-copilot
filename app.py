"""Part F: FastAPI service for the Swiggy Care Copilot (localhost only).

Start:  uvicorn app:app --host 127.0.0.1 --port 8000
Docs:   http://127.0.0.1:8000/docs
"""
import json
import os
import threading
from datetime import datetime
from typing import Literal, Optional

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket

MODEL_VERSION = "v2"
app = FastAPI(title="Swiggy Care Copilot", version="1.0")
SESSIONS = {}                       # session_id -> Memory (one per conversation, in process memory only)
_LOCK = threading.Lock()


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    """Anything unexpected becomes a JSON error instead of a crashed worker."""
    return JSONResponse(status_code=500, content={"error": "internal_error", "detail": f"{type(exc).__name__}: {exc}"})


# ----------------------------------------------------------------------------- schemas
class OrderIn(BaseModel):
    """A cleaned order: the fields predict_one needs (no refund_requested)."""
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(default="API-REQUEST", max_length=40)
    customer_id: str = Field(min_length=1, max_length=40)
    order_date: str = Field(description="DD-MM-YYYY or YYYY-MM-DD")
    order_hour: int = Field(ge=0, le=23)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1, le=50)
    order_value_inr: float = Field(gt=0, le=100000)
    delivery_distance_km: float = Field(gt=0, le=100)
    promised_eta_min: int = Field(ge=1, le=300)
    actual_delivery_min: int = Field(ge=1, le=600)
    restaurant_rating: Optional[float] = Field(default=None, ge=1, le=5)
    customer_age: Optional[float] = Field(default=None, ge=13, le=100)
    customer_tenure_days: int = Field(ge=0, le=20000)
    orders_last_90d: int = Field(ge=0, le=500)
    avg_order_value_inr: float = Field(gt=0, le=100000)

    @field_validator("order_date")
    @classmethod
    def _date(cls, v):
        for fmt in ("%d-%m-%Y", "%Y-%m-%d"):
            try:
                datetime.strptime(v, fmt)
                return v
            except ValueError:
                pass
        raise ValueError("order_date must be DD-MM-YYYY or YYYY-MM-DD")


class TriageIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v):
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class AskIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(min_length=1, max_length=100, pattern=r"^[\w.\-]+$")


# ----------------------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    """Service status and the model versions in use."""
    choice = "tfidf"
    if os.path.exists("models/ticket_classifier.json"):
        choice = json.load(open("models/ticket_classifier.json"))["chosen"]
    return {"status": "ok", "model_version": MODEL_VERSION, "model_type": type(load_model(MODEL_VERSION)).__name__,
            "risk_threshold": RISK_THRESHOLD, "ticket_classifier": choice, "open_sessions": len(SESSIONS)}


@app.post("/predict-risk")
def predict_risk(order: OrderIn):
    """Refund-risk probability for one cleaned order (real-time mode)."""
    data = order.model_dump()
    for k in ("restaurant_rating", "customer_age"):
        if data[k] is None:
            data[k] = np.nan            # filled with the training median inside build_features
    p = predict_one(data, load_model(MODEL_VERSION))
    return {"order_id": order.order_id, "risk_probability": round(p, 6), "risk_threshold": RISK_THRESHOLD,
            "high_risk": bool(p >= RISK_THRESHOLD), "model_version": MODEL_VERSION}


@app.post("/triage")
def triage(ticket: TriageIn):
    """Category and confidence of a ticket text."""
    category, confidence = classify_ticket(ticket.text)
    return {"category": category, "confidence": round(confidence, 6)}


@app.post("/ask")
def ask(req: AskIn):
    """Run the care agent; one Memory is kept per session_id."""
    with _LOCK:
        mem = SESSIONS.setdefault(req.session_id, Memory())
    result = run_agent(req.message, mem)
    return {"session_id": req.session_id, "answer": result["answer"], "trace": result["trace"], "route": result["route"],
            "tools_called": result["tools_called"], "memory": result["memory"]}
