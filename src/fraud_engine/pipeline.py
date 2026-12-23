"""End-to-end pipeline: generate, train, compare, price the policy, monitor."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_generation import generate_transactions, time_split
from .policy import optimise_thresholds, policy_cost, policy_table
from .scoring import CATEGORICAL, FEATURES, NUMERIC, explain_case, rule_score

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def _rank01(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank(pct=True).to_numpy()


def metrics_at_capacity(y: np.ndarray, score: np.ndarray,
                        capacities=(0.01, 0.02, 0.05)) -> dict:
    order = np.argsort(-score)
    out = {}
    for cap in capacities:
        k = max(int(cap * len(y)), 1)
        top = order[:k]
        out[f"precision_at_{cap:.0%}"] = round(float(y[top].mean()), 4)
        out[f"recall_at_{cap:.0%}"] = round(
            float(y[top].sum() / max(y.sum(), 1)), 4)
    return out


def evaluate(y, score) -> dict:
    return {"pr_auc": round(float(average_precision_score(y, score)), 4),
            "roc_auc": round(float(roc_auc_score(y, score)), 4),
            **metrics_at_capacity(np.asarray(y), np.asarray(score))}


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    qs = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(qs) < 3:
        return 0.0
    e = np.histogram(expected, qs)[0] / len(expected)
    a = np.histogram(actual, np.clip(qs, -np.inf, np.inf))[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return round(float(np.sum((a - e) * np.log(a / e))), 4)


def run(n: int = 80_000, seed: int = 42) -> dict:
    df = generate_transactions(n=n, seed=seed)
    train, test, oot = time_split(df)
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    logistic = Pipeline([("pre", pre), ("clf", LogisticRegression(
        max_iter=1000))])
    hgb = Pipeline([("pre", ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])),
        ("clf", HistGradientBoostingClassifier(
            max_iter=450, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=20, l2_regularization=0.1, random_state=seed))])
    iso = Pipeline([("sc", StandardScaler()),
                    ("clf", IsolationForest(n_estimators=250,
                                            contamination=0.012,
                                            random_state=seed))])
    logistic.fit(train[FEATURES], train.is_fraud)
    hgb.fit(train[FEATURES], train.is_fraud)
    iso.fit(train[NUMERIC])

    def scores(d: pd.DataFrame) -> dict[str, np.ndarray]:
        rules = np.array([rule_score(r) for r in d.to_dict("records")])
        logi = logistic.predict_proba(d[FEATURES])[:, 1]
        grad = hgb.predict_proba(d[FEATURES])[:, 1]
        anom = _rank01(-iso.decision_function(d[NUMERIC]))
        # ensemble: supervised probability-led, anomaly as challenger signal
        ens = np.clip(0.35 * grad + 0.55 * logi
                      + 0.10 * (anom ** 8) * 0.20, 0, 1)
        return {"rules": rules, "logistic": logi,
                "gradient_boosting": grad, "isolation_forest": anom,
                "ensemble": ens}

    s_test, s_oot, s_train = scores(test), scores(oot), scores(train)
    rows = {}
    for name in s_oot:
        rows[name] = {**evaluate(oot.is_fraud, s_oot[name]),
                      "test_pr_auc": round(float(average_precision_score(
                          test.is_fraud, s_test[name])), 4)}
    methods = pd.DataFrame(rows).T

    # policy thresholds priced on test, judged on OOT
    th = optimise_thresholds(test, s_test["ensemble"])
    pol_oot = policy_table(oot, s_oot["ensemble"], th)
    approve_all = policy_cost(oot, np.zeros(len(oot)),
                              {"step_up": 2, "review": 3, "block": 4})
    policy_total = float(pol_oot["cost"].sum())
    band_oot = np.select(
        [s_oot["ensemble"] >= th["block"], s_oot["ensemble"] >= th["review"],
         s_oot["ensemble"] >= th["step_up"]],
        ["block", "manual_review", "step_up"], default="approve")
    legit = oot.is_fraud.to_numpy() == 0
    false_decline_rate = float(((band_oot == "block") & legit).sum()
                               / max(legit.sum(), 1))
    alert_rate = float((band_oot == "manual_review").mean())
    fraud_caught = float(oot.is_fraud.to_numpy()[
        np.isin(band_oot, ["manual_review", "block"])].sum()
        / max(oot.is_fraud.sum(), 1))

    # cost curve: single review threshold sweep on OOT (money view)
    curve = []
    for t in np.round(np.concatenate([[0.005, 0.01, 0.02, 0.03],
                                      np.arange(0.05, 0.85, 0.05)]), 3):
        th_t = {"step_up": float(t), "review": float(t), "block": 2.0}
        curve.append({"threshold": float(t),
                      "alert_rate_pct": round(
                          100 * float((s_oot["ensemble"] >= t).mean()), 2),
                      "total_cost": round(policy_cost(
                          oot, s_oot["ensemble"], th_t), 0)})
    cost_curve = pd.DataFrame(curve)

    # calibration (ensemble, OOT deciles of score)
    cal = pd.DataFrame({"score": s_oot["ensemble"], "y": oot.is_fraud})
    cal["bin"] = pd.qcut(cal.score.rank(method="first"), 10, labels=False)
    calibration = cal.groupby("bin").agg(
        mean_score=("score", "mean"), fraud_rate=("y", "mean"),
        txns=("y", "size")).reset_index()

    # drift: score PSI + feature PSI train vs OOT
    drift = [{"feature": "ensemble_score",
              "psi": psi(s_train["ensemble"], s_oot["ensemble"])}]
    for f in ["velocity_1h", "ip_risk", "device_age_days", "amount",
              "merchant_risk", "geo_mismatch"]:
        drift.append({"feature": f,
                      "psi": psi(train[f].to_numpy(float),
                                 oot[f].to_numpy(float))})
    drift_df = pd.DataFrame(drift)

    # channel performance / fairness-style slice check
    chan = []
    for ch, idx in oot.groupby("channel").groups.items():
        pos = oot.index.get_indexer(idx)
        y = oot.loc[idx, "is_fraud"].to_numpy()
        chan.append({"channel": ch, "txns": len(idx),
                     "fraud_rate_pct": round(100 * y.mean(), 2),
                     "pr_auc": round(float(average_precision_score(
                         y, s_oot["ensemble"][pos])), 4) if y.sum() else None,
                     "alert_rate_pct": round(100 * float(
                         (band_oot[pos] == "manual_review").mean()), 2),
                     "block_rate_pct": round(100 * float(
                         (band_oot[pos] == "block").mean()), 2)})
    channel_df = pd.DataFrame(chan)

    fraud_mix = (df[df.is_fraud == 1].fraud_type.value_counts(normalize=True)
                 .mul(100).round(1).rename("share_of_fraud_pct")
                 .reset_index())

    # sample AI-explained cases from OOT
    oot_scored = oot.assign(score=s_oot["ensemble"], band=band_oot)
    samples = []
    picks = [("fraud_caught", oot_scored[(oot_scored.is_fraud == 1)
                                         & (oot_scored.band != "approve")]
              .sort_values("score", ascending=False).head(1)),
             ("false_positive_review",
              oot_scored[(oot_scored.is_fraud == 0)
                         & (oot_scored.band == "manual_review")]
              .sort_values("score", ascending=False).head(1)),
             ("missed_fraud", oot_scored[(oot_scored.is_fraud == 1)
                                         & (oot_scored.band == "approve")]
              .sort_values("score", ascending=False).head(1))]
    for label, sub in picks:
        if len(sub):
            r = sub.iloc[0].to_dict()
            samples.append({"case": label, "actual_fraud": int(r["is_fraud"]),
                            "fraud_type": r["fraud_type"],
                            **explain_case(r, float(r["score"]), th)})

    RESULTS.mkdir(parents=True, exist_ok=True)
    methods.to_csv(RESULTS / "methods_comparison.csv")
    pol_oot.to_csv(RESULTS / "policy_bands_oot.csv", index=False)
    cost_curve.to_csv(RESULTS / "cost_curve.csv", index=False)
    calibration.to_csv(RESULTS / "calibration_oot.csv", index=False)
    drift_df.to_csv(RESULTS / "drift_psi.csv", index=False)
    channel_df.to_csv(RESULTS / "channel_performance.csv", index=False)
    fraud_mix.to_csv(RESULTS / "fraud_mix.csv", index=False)
    df.head(2000).to_csv(RESULTS / "sample_transactions.csv", index=False)
    (RESULTS / "sample_cases.json").write_text(json.dumps(samples, indent=2))

    summary = {
        "synthetic": True,
        "transactions": int(len(df)),
        "fraud_rate_pct": round(100 * float(df.is_fraud.mean()), 2),
        "splits": {k: {"txns": int(len(d)),
                       "fraud_rate_pct": round(100 * float(d.is_fraud.mean()), 2)}
                   for k, d in [("train", train), ("test", test),
                                ("oot", oot)]},
        "methods_oot": {k: rows[k] for k in rows},
        "recommended": "ensemble",
        "thresholds": th,
        "oot_policy": {
            "total_cost": round(policy_total, 0),
            "approve_all_cost": round(approve_all, 0),
            "cost_saved_pct": round(100 * (1 - policy_total / approve_all), 1),
            "alert_rate_pct": round(100 * alert_rate, 2),
            "false_decline_rate_pct": round(100 * false_decline_rate, 3),
            "fraud_caught_review_block_pct": round(100 * fraud_caught, 1),
        },
        "score_psi_train_oot": float(drift_df.iloc[0]["psi"]),
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    (ROOT / "artifacts").mkdir(exist_ok=True)
    joblib.dump({"logistic": logistic, "hgb": hgb, "iso": iso,
                  "thresholds": th},
                ROOT / "artifacts" / "model_bundle.joblib")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
