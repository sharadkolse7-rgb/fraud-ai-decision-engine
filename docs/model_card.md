# Model Card - Fraud Decision Engine (synthetic demo)

## Intended use
Demonstrate real-time fraud decisioning design: scoring, priced policy
bands, analyst explanation and monitoring. Not for production decisions.

## Data
80,000 fully synthetic transactions, 180 days, 1.36% fraud. Fraud types:
card-not-present 37.0%, BNPL first-party 36.0%, velocity burst 11.7%,
account takeover 8.8%, card-present counterfeit 6.5% of fraud.
Time split train/test/OOT 48,097 / 15,900 / 16,003. Features are
point-in-time; labels assumed delayed (chargebacks) and never features.

## Models
Rules engine (transparent points), logistic regression, histogram
gradient boosting, isolation forest, logistic-led ensemble
(0.55 / 0.35 / 0.10 anomaly). OOT PR-AUC: ensemble 0.178, logistic
0.190, boosting 0.127, rules 0.116, isolation forest 0.090.
Ensemble recall at 5% alert capacity: 50.5% OOT.

## Policy
Bands approve <2%, step-up 2-12%, review 12-35%, block >=35%, priced on
test data under review-rate <=3% and legit-block <=0.6% constraints.
Costs: approved fraud 85% of amount; step-up residual 25% + 3 friction;
review 12 + 5% residual; false decline 25 + 4% margin. OOT cost saved
56.5% vs approve-all; alert rate 1.33%; false decline 0.051%.

## AI explanation layer and LLM guardrails (production design)
Implemented: deterministic reason codes + template analyst summary.
Every claim traces to a feature value or fired rule; tested for
grounding. Not implemented and not claimed: LLM API calls.
Production LLM design: input is only the structured payload (score,
band, reason codes, feature facts); system instruction forbids new
facts, numbers or customer claims; output validated by extracting all
numbers and checking them against the payload; any mismatch falls back
to the deterministic template; summaries logged with model version for
audit; analyst feedback captured as labels, never auto-trained without
review. PII minimised: no names, card numbers or free-text customer
data in the prompt.

## Monitoring
Score PSI 0.0025 train vs OOT; IP-risk PSI 0.036 is the largest feature
drift. Daily production monitoring: alert rate vs queue capacity,
precision on reviewed alerts, false-decline complaints, calibration by
decile, PSI by feature and channel, step-up pass rate.

## Risks and limitations
Synthetic generating process favours logistic form; real fraud adapts.
No graph/device-sharing features, no behavioural biometrics, simulated
velocity, assumed costs, blocked-transaction label bias, label delay.
Channel slice check only; no protected-attribute fairness assessment is
possible or claimed on synthetic data.
