"""Synthetic transaction generation.

Fully synthetic. No real customer, bank, card scheme or bureau data.
Features are observable at transaction time. The fraud label is assumed to
arrive later through chargebacks / confirmed cases (label delay), so it is
never used as a feature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CHANNELS = ["card_not_present", "bnpl_checkout", "card_present", "wallet"]
MERCHANTS = ["grocery", "electronics", "travel", "gaming", "crypto_like",
             "fashion", "food_delivery", "utilities", "jewellery"]
MERCHANT_RISK = {"grocery": .05, "electronics": .45, "travel": .35,
                 "gaming": .65, "crypto_like": .85, "fashion": .30,
                 "food_delivery": .10, "utilities": .05, "jewellery": .70}


def generate_transactions(n: int = 80_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_cust = 9_000
    cust_tenure = rng.gamma(2.2, 14, n_cust).clip(0, 96)          # months
    cust_avg_amt = rng.lognormal(4.6, 0.55, n_cust)               # ~100 units
    cust_home_risk = rng.beta(2, 8, n_cust)

    cust = rng.integers(0, n_cust, n)
    # 180 days, sorted so time split is honest
    day = np.sort(rng.uniform(0, 180, n))
    hour = rng.choice(24, n, p=_hour_p())
    oot = day >= 144  # last 20% period: drift regime
    channel = rng.choice(CHANNELS, n, p=[.38, .24, .23, .15])
    merchant = rng.choice(MERCHANTS, n,
                          p=[.20, .13, .08, .09, .05, .13, .16, .10, .06])
    m_risk = np.array([MERCHANT_RISK[m] for m in merchant])

    tenure = cust_tenure[cust]
    avg_amt = cust_avg_amt[cust]
    amount = rng.lognormal(np.log(avg_amt), 0.75)
    # occasional amount spikes
    spike = rng.random(n) < 0.04
    amount = np.where(spike, amount * rng.uniform(3, 9, n), amount)
    amount = amount.clip(1, 20000).round(2)
    amt_z = ((np.log(amount) - np.log(avg_amt)) / 0.75).round(3)

    device_age_days = rng.gamma(1.6, 180, n).clip(0, 1500)
    new_device = rng.random(n) < np.where(oot, 0.10, 0.07)
    device_age_days = np.where(new_device, rng.uniform(0, 3, n), device_age_days)
    ip_risk = rng.beta(2, 9, n) + np.where(oot, 0.015, 0)
    ip_risk = ip_risk.clip(0, 1).round(3)
    geo_mismatch = (rng.random(n) < 0.05 + 0.10 * ip_risk).astype(int)
    velocity_1h = rng.poisson(0.7 + 1.6 * (channel == "bnpl_checkout"), n)
    velocity_24h = velocity_1h + rng.poisson(2.2, n)
    burst = rng.random(n) < np.where(oot, 0.035, 0.025)
    velocity_1h = velocity_1h + np.where(burst, rng.integers(4, 12, n), 0)
    velocity_24h = velocity_24h + np.where(burst, rng.integers(6, 20, n), 0)
    prior_declines_7d = rng.poisson(0.25 + 0.8 * burst, n)
    night = ((hour <= 4) | (hour >= 23)).astype(int)
    first_merchant = (rng.random(n) < 0.18).astype(int)
    bnpl_instalments = np.where(channel == "bnpl_checkout",
                                rng.choice([3, 4, 6, 12], n), 0)

    # latent fraud logit from observable signals + noise
    logit = (-7.25
             + 1.15 * (channel == "card_not_present")
             + 0.85 * (channel == "bnpl_checkout")
             - 0.55 * (channel == "card_present")
             + 1.55 * m_risk
             + 0.42 * np.clip(amt_z, -2, 4)
             + 0.16 * np.clip(velocity_1h, 0, 12)
             + 0.045 * np.clip(velocity_24h, 0, 30)
             + 1.25 * (device_age_days < 3)
             + 1.65 * ip_risk
             + 0.95 * geo_mismatch
             + 0.55 * night
             + 0.38 * np.clip(prior_declines_7d, 0, 5)
             + 0.45 * first_merchant
             - 0.012 * np.clip(tenure, 0, 72)
             + 0.55 * cust_home_risk[cust]
             + 0.55 * (velocity_1h >= 5) * (device_age_days < 3)
             + 0.45 * np.clip(amt_z, 0, 4) * m_risk
             + 0.50 * (channel == "bnpl_checkout") * (tenure < 3)
             + 0.40 * geo_mismatch * ip_risk
             + 0.06 * np.clip(velocity_1h, 0, 12) ** 1.5 / 3
             + rng.normal(0, 0.40, n))
    p_fraud = 1 / (1 + np.exp(-logit))
    is_fraud = (rng.random(n) < p_fraud).astype(int)

    fraud_type = np.array(["none"] * n, dtype=object)
    f = is_fraud == 1
    fraud_type[f & (channel == "bnpl_checkout")] = "bnpl_first_party"
    fraud_type[f & (channel == "card_not_present") & (device_age_days < 3)] = \
        "account_takeover"
    fraud_type[f & (fraud_type == "none") & (velocity_1h >= 5)] = "velocity_burst"
    fraud_type[f & (fraud_type == "none")] = "card_not_present"
    fraud_type[f & (channel == "card_present")] = "card_present_counterfeit"

    df = pd.DataFrame({
        "txn_id": np.arange(1, n + 1),
        "customer_id": cust,
        "day": day.round(3),
        "hour": hour,
        "channel": channel,
        "merchant_category": merchant,
        "merchant_risk": m_risk.round(3),
        "amount": amount,
        "amount_zscore": amt_z,
        "customer_tenure_months": tenure.round(1),
        "device_age_days": device_age_days.round(1),
        "ip_risk": ip_risk,
        "geo_mismatch": geo_mismatch,
        "velocity_1h": velocity_1h,
        "velocity_24h": velocity_24h,
        "prior_declines_7d": prior_declines_7d,
        "night_txn": night,
        "first_time_merchant": first_merchant,
        "bnpl_instalments": bnpl_instalments,
        "is_fraud": is_fraud,
        "fraud_type": fraud_type,
    })
    return df


def _hour_p() -> np.ndarray:
    p = np.array([2, 1.4, 1, .8, .8, 1.2, 2.4, 4, 5.5, 6, 6.5, 7,
                  7.5, 7.5, 7, 7, 7.5, 8, 8.5, 8, 7, 5.5, 4, 2.8], float)
    return p / p.sum()


def time_split(df: pd.DataFrame):
    """60/20/20 by time. No shuffling: fraud patterns drift."""
    train = df[df.day < 108].copy()
    test = df[(df.day >= 108) & (df.day < 144)].copy()
    oot = df[df.day >= 144].copy()
    return train, test, oot
