# Real-Time Fraud Decision Engine with AI Case Explanation

By Sharad Kolse. Synthetic demonstration - no real customer, bank, card
scheme or bureau data.

**Live demo:** https://fraud-decision-engine-sharad.streamlit.app/
**Portfolio:** https://sharadkolse7-rgb.github.io/

## Business problem

A fintech approving card and BNPL transactions in real time has three
costs pulling against each other: fraud loss if a bad transaction is
approved, lost margin and churn if a good customer is blocked, and
analyst cost if everything is sent to manual review. A classifier alone
does not solve this. The decision policy - approve, step-up verification,
manual review, block - has to be priced, and every alert needs an
explanation an analyst can trust.

This project builds that full loop on 80,000 synthetic transactions
(1.36% fraud): card-not-present, BNPL first-party, account takeover,
velocity burst and card-present fraud, with device/IP, merchant,
velocity, geography and amount-anomaly signals.

## Architecture

```mermaid
flowchart LR
    A[Transaction] --> B[Point-in-time features<br/>velocity, device, IP, merchant]
    B --> C[Rules engine]
    B --> D[Logistic regression]
    B --> E[Gradient boosting]
    B --> F[Isolation forest anomaly]
    C --> G[Ensemble score]
    D --> G
    E --> G
    F --> G
    G --> H{Priced policy bands}
    H -->|low| I[Approve]
    H -->|medium| J[Step-up verification]
    H -->|high| K[Manual review]
    H -->|very high| L[Block]
    K --> M[Grounded AI case explanation<br/>reason codes to analyst summary]
    G --> N[Monitoring<br/>PSI, calibration, alert rate]
```

Features are observable at transaction time only. Fraud labels are
assumed to arrive later through chargebacks and confirmed cases (label
delay), so the label is never a feature. Train/test/out-of-time split is
by time (48,097 / 15,900 / 16,003), never shuffled, because fraud
patterns drift.

## Methods compared (out-of-time)

| Method | PR-AUC | ROC-AUC | Precision@1% | Recall@5% |
|---|---|---|---|---|
| Rules engine | 0.116 | 0.767 | 0.231 | 0.383 |
| Logistic regression | 0.190 | 0.852 | 0.331 | 0.486 |
| Gradient boosting | 0.127 | 0.845 | 0.194 | 0.481 |
| Isolation forest | 0.090 | 0.764 | 0.200 | 0.332 |
| **Ensemble (recommended)** | **0.178** | **0.847** | **0.300** | **0.505** |

PR-AUC is the primary metric: at a 1.34% out-of-time fraud rate,
ROC-AUC flatters every method. Recall at 5% is recall inside a fixed
analyst alert capacity.

**The call:** logistic-led ensemble (55% logistic, 35% gradient
boosting, 10% anomaly signal). It has the best test PR-AUC (0.146) and
the best out-of-time recall at 5% alert capacity (50.5%). Logistic alone
has slightly higher out-of-time PR-AUC (0.190 vs 0.178) and is simpler;
the ensemble earns its place on recall at fixed queue capacity and on
robustness when fraud patterns shift, because the anomaly component does
not depend on yesterday's labels. Rules stay in production as a
transparent guardrail and reason-code source, not as the scorer.

## Priced decision policy

Thresholds are chosen on test data by minimising total cost, subject to
manual-review rate at most 3% (queue capacity) and legit block rate at
most 0.6%. Cost assumptions: approved fraud loses 85% of amount,
step-up leaves 25%, review leaves 5% plus 12 units analyst cost,
blocking a legit transaction costs 25 units plus 4% margin.

Chosen bands: approve below 2%, step-up 2-12%, manual review 12-35%,
block at 35%+.

Out-of-time result: total cost 30,682 vs 70,585 for approve-everything
(**56.5% saved**), alert rate 1.33%, false decline rate 0.051% of legit
transactions, 25.7% of fraud lands in review/block and a further large
share is pushed into step-up verification. See
`results/policy_bands_oot.csv` and `results/cost_curve.csv`.

## AI case explanation - grounded, not hallucinated

Every scored transaction gets reason codes from fired rules and feature
checks, then a deterministic analyst summary built only from those
facts. Example from the out-of-time set:

> Decision: block (fraud score 70.9%). Amount 100 via card not present
> at a gaming merchant. Velocity 9/hour, device age 79 days, IP risk
> 0.28, amount z-score 0.9 versus customer history. Risk drivers: high
> transaction velocity in the last hour; high transaction velocity in
> the last 24 hours; transaction geography does not match customer
> profile; high-risk merchant category.

This demo does **not** call an LLM API and does not claim to. The
production design is documented in `docs/model_card.md`: an LLM may
rephrase the grounded summary only from the structured reason-code
payload, with numeric-fact checking, no new claims allowed, and the
deterministic template as fallback. That is how GenAI belongs in a
fraud queue - analyst speed with auditability, not free-text invention.

## Monitoring

Score PSI train vs out-of-time: 0.0025 (stable). IP risk drifts most
(PSI 0.036) and is the first feature to watch. Calibration by score
decile, channel performance (BNPL PR-AUC 0.218, card-not-present
0.184, card-present 0.105, wallet 0.092) and alert/block rates by
channel are in `results/`. Channel slices are the fairness-style check
available here: no channel is silently over-blocked.

## Run it

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m fraud_engine.pipeline   # regenerate results/
python -m pytest -q                               # 9 tests
streamlit run app.py                              # dashboard
uvicorn api.main:app --port 8000                  # POST /score, GET /health
```

SQL feature mart and monitoring queries (DuckDB compatible) are in
`sql/` and executed in the test suite.

## Limitations

- Synthetic data with a known generating process; real fraud is
  adversarial and adapts to the model. Metrics are method proof, not a
  production performance claim.
- Velocity features are simulated, not computed from a real event
  stream; production needs a feature store with point-in-time joins.
- Cost parameters are documented assumptions, not a specific issuer's
  economics. Thresholds must be re-priced on real loss and queue data.
- No graph/network features (shared devices, mule rings), no
  behavioural biometrics, no 3-D Secure outcome data.
- Explanation layer is template-based by design; LLM rephrasing is a
  documented design, not implemented or claimed.
- Label delay and reject-inference style bias apply: blocked
  transactions never reveal whether they were truly fraud.

## Two-minute interview defence

"Fraud is a pricing problem wearing a classification costume. I built
80,000 synthetic transactions at 1.36% fraud, split by time, and
compared rules, logistic, gradient boosting and isolation forest on
PR-AUC and recall at fixed alert capacity, because ROC-AUC lies at this
base rate. The logistic-led ensemble won on test PR-AUC and caught
50.5% of out-of-time fraud inside the top 5% of scores. Then I priced
the decision: approve, step-up, review and block bands chosen by
minimising fraud loss plus false-decline plus analyst cost, with queue
and false-decline caps. Out-of-time that saved 56.5% versus approving
everything at a 1.33% alert rate and 0.05% false declines. Every alert
carries reason codes and a grounded analyst summary - deterministic in
the demo, with the LLM guardrail design documented, because in a fraud
queue an explanation that invents facts is worse than none."

Likely questions: why PR-AUC over ROC-AUC; how thresholds move if
analyst capacity halves; what happens when fraudsters adapt (drift
monitoring, anomaly challenger, rule guardrails); label delay and
blocked-transaction bias; how the LLM layer is prevented from
hallucinating; why logistic beats boosting here and when that flips.
