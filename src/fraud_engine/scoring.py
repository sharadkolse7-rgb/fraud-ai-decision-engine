"""Rules, heuristic fallback scorer and grounded AI case explanation.

The explanation generator is deterministic and template-based. It only
states facts present in the transaction features and the reason codes that
fired. It does not call an LLM API and does not claim to. README/docs
describe how a production LLM layer would be grounded on these same
reason codes with guardrails.
"""
from __future__ import annotations

import math

NUMERIC = ["amount", "amount_zscore", "customer_tenure_months",
           "device_age_days", "ip_risk", "geo_mismatch", "velocity_1h",
           "velocity_24h", "prior_declines_7d", "night_txn",
           "first_time_merchant", "merchant_risk", "bnpl_instalments", "hour"]
CATEGORICAL = ["channel", "merchant_category"]
FEATURES = NUMERIC + CATEGORICAL


def rule_points(t: dict) -> tuple[int, list[str]]:
    """Transparent rules engine. Returns points and fired rule names."""
    pts, fired = 0, []
    def add(cond, p, name):
        nonlocal pts
        if cond:
            pts += p
            fired.append(name)
    add(t.get("velocity_1h", 0) >= 5, 30, "velocity_1h>=5")
    add(t.get("velocity_24h", 0) >= 12, 20, "velocity_24h>=12")
    add(t.get("device_age_days", 999) < 3, 25, "new_device<3d")
    add(t.get("ip_risk", 0) >= 0.7, 25, "ip_risk>=0.7")
    add(bool(t.get("geo_mismatch")), 20, "geo_mismatch")
    add(t.get("amount_zscore", 0) >= 2.5, 20, "amount_z>=2.5")
    add(t.get("merchant_risk", 0) >= 0.65, 15, "high_risk_merchant")
    add(t.get("prior_declines_7d", 0) >= 2, 15, "prior_declines>=2")
    add(bool(t.get("night_txn")) and t.get("channel") == "card_not_present",
        10, "night_cnp")
    add(t.get("customer_tenure_months", 99) < 3
        and t.get("channel") == "bnpl_checkout", 15, "new_customer_bnpl")
    return pts, fired


def rule_score(t: dict) -> float:
    pts, _ = rule_points(t)
    return 1 / (1 + math.exp(-(pts - 55) / 18))


def heuristic_score(t: dict) -> float:
    """Fallback demo scorer when no trained artifact is present (cloud)."""
    z = (-4.6
         + 0.9 * (t.get("channel") == "card_not_present")
         + 0.65 * (t.get("channel") == "bnpl_checkout")
         + 1.3 * float(t.get("merchant_risk", 0.2))
         + 0.35 * max(-2, min(4, float(t.get("amount_zscore", 0))))
         + 0.13 * min(12, float(t.get("velocity_1h", 0)))
         + 1.0 * (float(t.get("device_age_days", 999)) < 3)
         + 1.4 * float(t.get("ip_risk", 0))
         + 0.8 * bool(t.get("geo_mismatch"))
         + 0.3 * min(5, float(t.get("prior_declines_7d", 0))))
    return 1 / (1 + math.exp(-z))


REASON_TEXT = {
    "velocity_1h>=5": "high transaction velocity in the last hour",
    "velocity_24h>=12": "high transaction velocity in the last 24 hours",
    "new_device<3d": "device first seen less than 3 days ago",
    "ip_risk>=0.7": "high-risk IP address",
    "geo_mismatch": "transaction geography does not match customer profile",
    "amount_z>=2.5": "amount far above this customer's usual spend",
    "high_risk_merchant": "high-risk merchant category",
    "prior_declines>=2": "multiple recent declines",
    "night_cnp": "card-not-present transaction at night",
    "new_customer_bnpl": "new customer using BNPL checkout",
}


def reason_codes(t: dict) -> list[str]:
    _, fired = rule_points(t)
    extra = []
    if float(t.get("amount_zscore", 0)) >= 1.5 and "amount_z>=2.5" not in fired:
        extra.append("amount above this customer's usual spend")
    if float(t.get("ip_risk", 0)) >= 0.45 and "ip_risk>=0.7" not in fired:
        extra.append("elevated IP risk")
    if float(t.get("velocity_1h", 0)) >= 3 and "velocity_1h>=5" not in fired:
        extra.append("elevated velocity in the last hour")
    return [REASON_TEXT[f] for f in fired] + extra


def decision_band(score: float, thresholds: dict) -> str:
    if score >= thresholds["block"]:
        return "block"
    if score >= thresholds["review"]:
        return "manual_review"
    if score >= thresholds["step_up"]:
        return "step_up"
    return "approve"


BAND_ACTION = {
    "approve": "Approve with no friction.",
    "step_up": "Step-up verification (OTP / biometric) before approval.",
    "manual_review": "Hold and route to fraud analyst queue.",
    "block": "Block transaction and notify customer through a trusted channel.",
}


def explain_case(t: dict, score: float, thresholds: dict) -> dict:
    """Grounded analyst summary. Every claim traces to a feature above."""
    band = decision_band(score, thresholds)
    reasons = reason_codes(t)
    facts = (f"Amount {float(t.get('amount', 0)):,.0f} via "
             f"{str(t.get('channel', 'unknown')).replace('_', ' ')} at a "
             f"{str(t.get('merchant_category', 'unknown')).replace('_', ' ')} "
             f"merchant. Velocity {int(t.get('velocity_1h', 0))}/hour, "
             f"device age {float(t.get('device_age_days', 0)):,.0f} days, "
             f"IP risk {float(t.get('ip_risk', 0)):.2f}, amount z-score "
             f"{float(t.get('amount_zscore', 0)):.1f} versus customer history.")
    if reasons:
        why = "Risk drivers: " + "; ".join(reasons[:4]) + "."
    else:
        why = "No individual risk rule fired; score reflects the overall pattern."
    summary = (f"Decision: {band.replace('_', ' ')} "
               f"(fraud score {score:.1%}). {facts} {why} "
               f"Recommended action: {BAND_ACTION[band]}")
    return {"score": round(float(score), 4), "decision": band,
            "reason_codes": reasons, "analyst_summary": summary,
            "explanation_method": "deterministic grounded template from "
                                  "reason codes; no LLM API called"}
