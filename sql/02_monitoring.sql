-- Monitoring aggregates by channel (DuckDB compatible).
-- In production these run daily; alert rate and fraud rate are tracked
-- against review-queue capacity, not just model accuracy.
SELECT
    channel,
    COUNT(*) AS txns,
    ROUND(100.0 * AVG(is_fraud), 2) AS fraud_rate_pct,
    ROUND(AVG(amount), 2) AS avg_amount,
    ROUND(100.0 * AVG(CASE WHEN velocity_1h >= 5 THEN 1 ELSE 0 END), 2)
        AS velocity_burst_pct,
    ROUND(100.0 * AVG(CASE WHEN device_age_days < 3 THEN 1 ELSE 0 END), 2)
        AS new_device_pct,
    ROUND(AVG(ip_risk), 3) AS avg_ip_risk
FROM transactions
GROUP BY channel
ORDER BY fraud_rate_pct DESC;
