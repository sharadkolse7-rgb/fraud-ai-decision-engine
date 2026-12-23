"""Cost-based decision policy. Thresholds chosen by money, not accuracy."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Cost assumptions (currency units, documented in model card)
FRAUD_LOSS_RATE = 0.85      # net loss on approved fraud, share of amount
STEPUP_FRAUD_RATE = 0.25    # residual loss after step-up verification
REVIEW_FRAUD_RATE = 0.05    # residual loss after analyst review
STEPUP_FRICTION = 3.0       # legit customer friction / abandonment cost
REVIEW_COST = 12.0          # analyst cost per alert
REVIEW_DELAY = 2.0          # legit customer delay cost
FALSE_DECLINE_FIXED = 25.0  # churn / support cost of blocking a legit txn
FALSE_DECLINE_MARGIN = 0.04  # lost margin share of amount


def action_costs(df: pd.DataFrame) -> pd.DataFrame:
    amt, fraud = df["amount"].to_numpy(float), df["is_fraud"].to_numpy(int)
    return pd.DataFrame({
        "approve": np.where(fraud, FRAUD_LOSS_RATE * amt, 0.0),
        "step_up": np.where(fraud, STEPUP_FRAUD_RATE * amt, STEPUP_FRICTION),
        "manual_review": REVIEW_COST + np.where(
            fraud, REVIEW_FRAUD_RATE * amt, REVIEW_DELAY),
        "block": np.where(fraud, 0.0,
                          FALSE_DECLINE_FIXED + FALSE_DECLINE_MARGIN * amt),
    }, index=df.index)


def bands_from_thresholds(score: np.ndarray, th: dict) -> np.ndarray:
    return np.select(
        [score >= th["block"], score >= th["review"], score >= th["step_up"]],
        ["block", "manual_review", "step_up"], default="approve")


def policy_cost(df: pd.DataFrame, score: np.ndarray, th: dict) -> float:
    costs = action_costs(df)
    band = bands_from_thresholds(np.asarray(score), th)
    return float(sum(costs[b].to_numpy()[band == b].sum()
                     for b in costs.columns))


def optimise_thresholds(df: pd.DataFrame, score: np.ndarray) -> dict:
    """Grid search on validation data with operational constraints:
    manual review rate <= 3% (queue capacity), legit block rate <= 0.6%."""
    score = np.asarray(score)
    legit = df["is_fraud"].to_numpy() == 0
    best, best_cost = None, np.inf
    for t_step in [0.008, 0.012, 0.02, 0.03, 0.05]:
        for t_rev in [0.03, 0.05, 0.08, 0.12, 0.18]:
            if t_rev <= t_step:
                continue
            for t_block in [0.18, 0.25, 0.35, 0.5]:
                if t_block <= t_rev:
                    continue
                th = {"step_up": t_step, "review": t_rev, "block": t_block}
                band = bands_from_thresholds(score, th)
                if (band == "manual_review").mean() > 0.03:
                    continue
                if legit.sum() and ((band == "block") & legit).sum() / legit.sum() > 0.006:
                    continue
                c = policy_cost(df, score, th)
                if c < best_cost:
                    best, best_cost = th, c
    if best is None:  # relax queue constraint rather than return nothing
        for t_step in [0.02, 0.05, 0.1]:
            for t_rev in [0.18, 0.3, 0.45]:
                for t_block in [0.5, 0.65, 0.8]:
                    if not t_step < t_rev < t_block:
                        continue
                    th = {"step_up": t_step, "review": t_rev,
                          "block": t_block}
                    c = policy_cost(df, score, th)
                    if c < best_cost:
                        best, best_cost = th, c
    return best


def policy_table(df: pd.DataFrame, score: np.ndarray, th: dict) -> pd.DataFrame:
    band = bands_from_thresholds(np.asarray(score), th)
    costs = action_costs(df)
    rows = []
    total_fraud = max(int(df["is_fraud"].sum()), 1)
    for b in ["approve", "step_up", "manual_review", "block"]:
        m = band == b
        rows.append({
            "band": b, "txns": int(m.sum()),
            "share_pct": round(100 * m.mean(), 2),
            "fraud_in_band": int(df.loc[m, "is_fraud"].sum()),
            "fraud_capture_pct": round(
                100 * df.loc[m, "is_fraud"].sum() / total_fraud, 1),
            "band_fraud_rate_pct": round(
                100 * df.loc[m, "is_fraud"].mean(), 2) if m.sum() else 0.0,
            "cost": round(float(costs[b].to_numpy()[m].sum()), 0),
        })
    return pd.DataFrame(rows)
