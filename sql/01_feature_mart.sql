-- Feature mart: point-in-time transaction features (DuckDB compatible).
-- Velocity features must be computed from transactions BEFORE the current
-- one only. Labels arrive later (chargebacks) and are joined for training
-- only, never used as features.
SELECT
    txn_id,
    customer_id,
    day,
    hour,
    channel,
    merchant_category,
    merchant_risk,
    amount,
    amount_zscore,
    customer_tenure_months,
    device_age_days,
    ip_risk,
    geo_mismatch,
    velocity_1h,
    velocity_24h,
    prior_declines_7d,
    night_txn,
    first_time_merchant,
    bnpl_instalments,
    CASE WHEN device_age_days < 3 THEN 1 ELSE 0 END AS new_device_flag,
    CASE WHEN velocity_1h >= 5 THEN 1 ELSE 0 END AS velocity_burst_flag
FROM transactions;
