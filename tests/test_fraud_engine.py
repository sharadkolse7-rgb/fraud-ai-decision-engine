from pathlib import Path

import duckdb
import pandas as pd

from fraud_engine.data_generation import generate_transactions, time_split
from fraud_engine.policy import (bands_from_thresholds, optimise_thresholds,
                                 policy_cost, policy_table)
from fraud_engine.scoring import (FEATURES, decision_band, explain_case,
                                  heuristic_score, rule_points)

ROOT = Path(__file__).resolve().parents[1]
TH = {"step_up": 0.02, "review": 0.12, "block": 0.35}
RISKY = {"amount": 9000, "amount_zscore": 3.2, "channel": "card_not_present",
         "merchant_category": "crypto_like", "merchant_risk": 0.85,
         "customer_tenure_months": 2, "device_age_days": 1, "ip_risk": 0.9,
         "geo_mismatch": 1, "velocity_1h": 8, "velocity_24h": 15,
         "prior_declines_7d": 3, "night_txn": 1, "first_time_merchant": 1,
         "bnpl_instalments": 0, "hour": 2}
SAFE = {"amount": 60, "amount_zscore": -0.2, "channel": "card_present",
        "merchant_category": "grocery", "merchant_risk": 0.05,
        "customer_tenure_months": 60, "device_age_days": 900,
        "ip_risk": 0.05, "geo_mismatch": 0, "velocity_1h": 0,
        "velocity_24h": 1, "prior_declines_7d": 0, "night_txn": 0,
        "first_time_merchant": 0, "bnpl_instalments": 0, "hour": 11}


def test_data_shape_and_fraud_rate():
    df = generate_transactions(n=20000, seed=1)
    assert len(df) == 20000
    assert 0.005 < df.is_fraud.mean() < 0.025
    assert set(df.fraud_type) >= {"none", "bnpl_first_party"}


def test_no_label_leakage_in_features():
    assert "is_fraud" not in FEATURES
    assert "fraud_type" not in FEATURES


def test_time_split_no_overlap():
    df = generate_transactions(n=20000, seed=2)
    train, test, oot = time_split(df)
    assert train.day.max() < test.day.min() <= test.day.max() < oot.day.min()


def test_rules_fire_on_risky_not_safe():
    assert rule_points(RISKY)[0] >= 80
    assert rule_points(SAFE)[0] == 0
    assert heuristic_score(RISKY) > heuristic_score(SAFE)


def test_decision_bands():
    assert decision_band(0.001, TH) == "approve"
    assert decision_band(0.05, TH) == "step_up"
    assert decision_band(0.2, TH) == "manual_review"
    assert decision_band(0.9, TH) == "block"


def test_explanation_is_grounded():
    out = explain_case(RISKY, 0.4, TH)
    assert out["decision"] == "block"
    assert "velocity" in out["analyst_summary"]
    assert "no LLM API" in out["explanation_method"]
    safe = explain_case(SAFE, 0.001, TH)
    assert safe["reason_codes"] == []


def test_policy_cost_beats_approve_all_on_synthetic():
    df = generate_transactions(n=20000, seed=3)
    score = df.apply(lambda r: heuristic_score(r.to_dict()), axis=1).to_numpy()
    th = optimise_thresholds(df, score)
    assert th is not None
    approve_all = policy_cost(df, score * 0,
                              {"step_up": 2, "review": 3, "block": 4})
    assert policy_cost(df, score, th) < approve_all
    table = policy_table(df, score, th)
    assert table.txns.sum() == len(df)


def test_sql_runs_in_duckdb():
    df = generate_transactions(n=5000, seed=4)
    con = duckdb.connect()
    con.register("transactions", df)
    for name in ["01_feature_mart.sql", "02_monitoring.sql"]:
        sql = (ROOT / "sql" / name).read_text()
        out = con.execute(sql).fetchdf()
        assert len(out) > 0


def test_api_health_and_score():
    from fastapi.testclient import TestClient
    from api.main import app
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/score", json=RISKY)
    assert r.status_code == 200
    assert r.json()["decision"] in {"manual_review", "block", "step_up"}
