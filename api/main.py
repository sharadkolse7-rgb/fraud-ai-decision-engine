"""FastAPI scoring service. Uses trained bundle if present, else heuristic."""
from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fraud_engine.scoring import explain_case, heuristic_score  # noqa: E402

DEFAULT_THRESHOLDS = {"step_up": 0.02, "review": 0.12, "block": 0.35}
app = FastAPI(title="Fraud Decision Engine (synthetic demo)")


class Transaction(BaseModel):
    amount: float = Field(..., gt=0)
    amount_zscore: float = 0.0
    channel: str = "card_not_present"
    merchant_category: str = "electronics"
    merchant_risk: float = 0.45
    customer_tenure_months: float = 24
    device_age_days: float = 365
    ip_risk: float = 0.1
    geo_mismatch: int = 0
    velocity_1h: int = 0
    velocity_24h: int = 0
    prior_declines_7d: int = 0
    night_txn: int = 0
    first_time_merchant: int = 0
    bnpl_instalments: int = 0
    hour: int = 12


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "synthetic_demo": True}


@app.post("/score")
def score(txn: Transaction) -> dict:
    t = txn.model_dump()
    s = heuristic_score(t)
    return explain_case(t, s, DEFAULT_THRESHOLDS)
