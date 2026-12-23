"""Streamlit dashboard: Real-Time Fraud Decision Engine with AI explanation.

Synthetic demonstration by Sharad Kolse. Results read from results/;
the score tab uses the grounded explanation generator.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
from fraud_engine.scoring import explain_case, heuristic_score  # noqa: E402

INK, MUTED, LINE = "#1d1d1f", "#424245", "#d2d2d7"
BLUE, LBLUE, GREY, DGREY = "#0066cc", "#64b5f6", "#86868b", "#424245"

st.set_page_config(page_title="Fraud Decision Engine · Sharad Kolse",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
  html, body, [class*="css"] { font-family: -apple-system, BlinkMacSystemFont,
    "SF Pro Text", "SF Pro Display", Inter, "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased; }
  .stApp { background: #ffffff; color: #1d1d1f; }
  .block-container { max-width: 1100px; padding: 2.5rem 1.5rem 4rem; }
  header[data-testid="stHeader"] { background: rgba(255,255,255,.82); }
  section[data-testid="stSidebar"] { background: #f5f5f7; border-right: 1px solid #d2d2d7; }
  section[data-testid="stSidebar"] * { color: #1d1d1f; }
  h1, h2, h3 { color: #1d1d1f; letter-spacing: -.02em; font-weight: 700; }
  p, li, label { color: #424245; font-size: 1rem; line-height: 1.55; }
  a { color: #0066cc; }
  .hero { background: #ffffff; padding: 2.5rem 0 1.5rem; margin-bottom: 1rem; }
  .eyebrow { color: #424245; font-weight: 600; font-size: .95rem; margin-bottom: .75rem; }
  .hero h1 { font-size: clamp(2.4rem, 5vw, 3.8rem); line-height: 1.06;
    letter-spacing: -.03em; margin: 0 0 1rem; color: #1d1d1f; }
  .hero p { font-size: 1.2rem; line-height: 1.5; max-width: 780px; margin: 0; color: #424245; }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 1.5rem; }
  .badge { background: #f5f5f7; color: #424245; padding: 6px 14px;
    border-radius: 980px; font-size: .85rem; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 14px; margin: 1.5rem 0 .5rem; }
  .kpi { background: #f5f5f7; border-radius: 20px; padding: 24px; }
  .kpi .label { color: #424245; font-size: .9rem; font-weight: 600; }
  .kpi .value { color: #1d1d1f; font-size: 2.2rem; font-weight: 700;
    letter-spacing: -.02em; line-height: 1.12; margin: 6px 0 4px; }
  .kpi .note { color: #424245; font-size: .92rem; }
  .section { margin: 2.5rem 0 .5rem; }
  .section h2 { font-size: 1.8rem; margin: 0 0 6px; }
  .section p { margin: 0; max-width: 760px; }
  .callout { background: #f5f5f7; border-radius: 18px; padding: 20px 24px;
    margin: 1.25rem 0; color: #1d1d1f; line-height: 1.55; }
  .stTabs [data-baseweb="tab-list"] { gap: 4px; flex-wrap: wrap; background: #f5f5f7;
    border-radius: 980px; padding: 4px; width: fit-content; max-width: 100%; }
  .stTabs [data-baseweb="tab"] { background: transparent; border: 0;
    border-radius: 980px; padding: 8px 16px; color: #424245; font-weight: 500; }
  .stTabs [data-baseweb="tab"] p { color: #424245 !important; }
  .stTabs [aria-selected="true"] { background: #e8e8ed !important;
    color: #1d1d1f !important; box-shadow: 0 1px 4px rgba(0,0,0,.08); }
  .stTabs [aria-selected="true"] p { color: #1d1d1f !important; font-weight: 600; }
  div[data-testid="stDataFrame"] { border: 1px solid #d2d2d7;
    border-radius: 16px; overflow: hidden; }
  .stButton > button, .stFormSubmitButton > button { background: #0066cc;
    color: #ffffff; border: 0; border-radius: 980px; font-weight: 500;
    padding: .65rem 1.5rem; }
  .stButton > button:hover { background: #0077ed; color: #ffffff; }
  div[data-baseweb="select"] > div, div[data-baseweb="input"] > div,
  div[data-testid="stNumberInput"] input { background: #ffffff;
    border-color: #d2d2d7; color: #1d1d1f; border-radius: 12px; }
  .footer { color: #424245; border-top: 1px solid #d2d2d7; margin-top: 3rem;
    padding-top: 1.25rem; font-size: .9rem; }
  @media (max-width: 640px) { .block-container { padding: 1.5rem 1rem 3rem; } }
</style>
""", unsafe_allow_html=True)


def kpis(cards):
    html = "".join(
        f'<div class="kpi"><div class="label">{a}</div>'
        f'<div class="value">{b}</div><div class="note">{c}</div></div>'
        for a, b, c in cards)
    st.markdown(f'<div class="kpis">{html}</div>', unsafe_allow_html=True)


def section(title, sub):
    st.markdown(f'<div class="section"><h2>{title}</h2><p>{sub}</p></div>',
                unsafe_allow_html=True)


def chart(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=34, b=10),
                      paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                      font=dict(color=INK, size=13),
                      legend=dict(orientation="h", y=1.12, x=0,
                                  font=dict(color=MUTED)),
                      hoverlabel=dict(bgcolor="#ffffff", font_color=INK,
                                      bordercolor=LINE))
    fig.update_xaxes(gridcolor="#e8e8ed", zeroline=False,
                     tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor="#e8e8ed", zeroline=False,
                     tickfont=dict(color=MUTED))
    st.plotly_chart(fig, use_container_width=True,
                    config={"displayModeBar": False, "responsive": True})


summary = json.loads((RESULTS / "summary.json").read_text())
methods = pd.read_csv(RESULTS / "methods_comparison.csv", index_col=0)
policy = pd.read_csv(RESULTS / "policy_bands_oot.csv")
cost_curve = pd.read_csv(RESULTS / "cost_curve.csv")
calibration = pd.read_csv(RESULTS / "calibration_oot.csv")
drift = pd.read_csv(RESULTS / "drift_psi.csv")
channel = pd.read_csv(RESULTS / "channel_performance.csv")
fraud_mix = pd.read_csv(RESULTS / "fraud_mix.csv")
cases = json.loads((RESULTS / "sample_cases.json").read_text())
th = summary["thresholds"]
ens = summary["methods_oot"]["ensemble"]
pol = summary["oot_policy"]

with st.sidebar:
    st.markdown("### Risk Portfolio")
    st.markdown("**Sharad Kolse**  \nSenior Data Scientist · Credit Risk")
    st.divider()
    st.markdown("**What this proves**")
    st.markdown("- Real-time fraud decisioning, not just a classifier\n"
                "- Thresholds priced by money and queue capacity\n"
                "- Rules, ML and anomaly methods compared honestly\n"
                "- AI case explanation grounded in reason codes")
    st.caption("Fully synthetic transactions. No real customer, bank or "
               "card data.")

st.markdown(f"""
<div class="hero">
  <div class="eyebrow">Fraud · Real-time decisioning · AI explanation</div>
  <h1>Stop fraud.<br>Do not block good customers.</h1>
  <p>Rules, logistic regression, gradient boosting and anomaly detection on
     the same 80,000 synthetic transactions, with decision bands priced by
     fraud loss, false declines and analyst capacity.</p>
  <div class="badges">
    <span class="badge">Synthetic data, honestly labelled</span>
    <span class="badge">Fraud rate {summary['fraud_rate_pct']}%</span>
    <span class="badge">Train / test / out-of-time split</span>
    <span class="badge">By Sharad Kolse</span>
  </div>
</div>
""", unsafe_allow_html=True)

kpis([("Ensemble PR-AUC (OOT)", f"{ens['pr_auc']:.3f}",
       "Primary metric at 1.34% fraud"),
      ("Recall at 5% alerts", f"{ens['recall_at_5%']:.1%}",
       "Fraud caught in top 5% scored"),
      ("Cost saved vs approve-all", f"{pol['cost_saved_pct']:.1f}%",
       "Out-of-time, priced policy"),
      ("False decline rate", f"{pol['false_decline_rate_pct']:.3f}%",
       "Legit transactions blocked")])

tabs = st.tabs(["Overview", "Methods", "Policy & cost", "Monitoring",
                "Score transaction"])

with tabs[0]:
    section("Where the fraud is",
            "Card-not-present and BNPL first-party fraud dominate. That is "
            "why channel, device and velocity features carry the model.")
    fig = go.Figure(go.Bar(x=fraud_mix.fraud_type.str.replace("_", " "),
                           y=fraud_mix.share_of_fraud_pct,
                           marker_color=[BLUE, LBLUE, GREY, DGREY, GREY],
                           text=[f"{v:.1f}%" for v in
                                 fraud_mix.share_of_fraud_pct],
                           textposition="outside"))
    fig.update_layout(yaxis_title="Share of fraud %")
    chart(fig)
    st.dataframe(channel, hide_index=True, use_container_width=True)
    st.markdown('<div class="callout"><b>The call:</b> logistic-led ensemble '
                '(logistic + gradient boosting + anomaly signal). Best test '
                'PR-AUC and best recall at 5% alert capacity out-of-time. '
                'Logistic alone is close and simpler; the ensemble earns its '
                'place on recall at fixed analyst capacity, not on ROC-AUC.'
                '</div>', unsafe_allow_html=True)

with tabs[1]:
    section("Four methods, one transaction stream",
            "PR-AUC is primary because fraud is rare. ROC-AUC flatters "
            "every method at this base rate.")
    names = [n.replace("_", " ").title() for n in methods.index]
    fig = go.Figure()
    fig.add_bar(x=names, y=methods.pr_auc, name="PR-AUC (OOT)",
                marker_color=BLUE)
    fig.add_bar(x=names, y=methods.test_pr_auc, name="PR-AUC (test)",
                marker_color=GREY)
    fig.update_layout(barmode="group", yaxis_title="PR-AUC")
    chart(fig)
    st.dataframe(methods.reset_index().rename(columns={"index": "method"}),
                 hide_index=True, use_container_width=True)

with tabs[2]:
    section("Decision bands priced by money",
            f"Thresholds chosen on test data: step-up {th['step_up']:.0%}, "
            f"review {th['review']:.0%}, block {th['block']:.0%}. "
            "Review queue capped, false declines capped.")
    st.dataframe(policy, hide_index=True, use_container_width=True)
    fig = go.Figure(go.Scatter(x=cost_curve.threshold,
                               y=cost_curve.total_cost, mode="lines+markers",
                               line=dict(color=BLUE, width=3),
                               marker=dict(color=BLUE)))
    fig.update_layout(xaxis_title="Review threshold",
                      yaxis_title="Total cost (OOT, currency units)")
    chart(fig)
    kpis([("Alert rate", f"{pol['alert_rate_pct']:.2f}%",
           "Manual review queue load"),
          ("Fraud in review + block",
           f"{pol['fraud_caught_review_block_pct']:.1f}%",
           "Rest handled by step-up or missed"),
          ("Policy cost", f"{pol['total_cost']:,.0f}",
           f"vs {pol['approve_all_cost']:,.0f} approve-all")])

with tabs[3]:
    section("Monitoring: calibration and drift",
            "Score PSI train vs out-of-time is "
            f"{summary['score_psi_train_oot']:.4f}. IP risk drifts most; "
            "that feature gets watched first in production.")
    fig = go.Figure()
    fig.add_bar(x=calibration.bin, y=calibration.mean_score * 100,
                name="Mean score %", marker_color=GREY)
    fig.add_bar(x=calibration.bin, y=calibration.fraud_rate * 100,
                name="Observed fraud %", marker_color=BLUE)
    fig.update_layout(barmode="group", xaxis_title="Score decile",
                      yaxis_title="%")
    chart(fig)
    fig = go.Figure(go.Bar(x=drift.psi, y=drift.feature, orientation="h",
                           marker_color=BLUE))
    fig.add_vline(x=0.10, line=dict(color=DGREY, dash="dash"))
    fig.update_layout(xaxis_title="PSI (train vs OOT)")
    chart(fig, height=320)

with tabs[4]:
    section("Score a transaction",
            "Grounded AI case explanation: every sentence traces to a "
            "feature or a fired reason code. Deterministic template, no "
            "LLM API called in this demo.")
    c1, c2 = st.columns(2)
    with c1:
        amount = st.number_input("Amount", 1.0, 20000.0, 850.0)
        channel_in = st.selectbox("Channel", ["card_not_present",
                                              "bnpl_checkout",
                                              "card_present", "wallet"])
        merchant = st.selectbox("Merchant category",
                                ["electronics", "gaming", "crypto_like",
                                 "grocery", "travel", "jewellery",
                                 "fashion", "food_delivery", "utilities"])
        amt_z = st.slider("Amount z-score vs customer history", -2.0, 4.0, 1.8)
        velocity = st.slider("Velocity last hour", 0, 15, 4)
    with c2:
        device_age = st.number_input("Device age (days)", 0.0, 1500.0, 2.0)
        ip_risk = st.slider("IP risk", 0.0, 1.0, 0.72)
        geo = st.checkbox("Geography mismatch", value=True)
        tenure = st.number_input("Customer tenure (months)", 0.0, 96.0, 8.0)
        declines = st.slider("Prior declines (7 days)", 0, 6, 1)
    risk_map = {"grocery": .05, "electronics": .45, "travel": .35,
                "gaming": .65, "crypto_like": .85, "fashion": .30,
                "food_delivery": .10, "utilities": .05, "jewellery": .70}
    txn = {"amount": amount, "amount_zscore": amt_z, "channel": channel_in,
           "merchant_category": merchant, "merchant_risk": risk_map[merchant],
           "customer_tenure_months": tenure, "device_age_days": device_age,
           "ip_risk": ip_risk, "geo_mismatch": int(geo),
           "velocity_1h": velocity, "velocity_24h": velocity * 2,
           "prior_declines_7d": declines, "night_txn": 0,
           "first_time_merchant": 1, "bnpl_instalments": 4
           if channel_in == "bnpl_checkout" else 0, "hour": 14}
    if st.button("Score transaction"):
        out = explain_case(txn, heuristic_score(txn), th)
        kpis([("Fraud score", f"{out['score']:.1%}", "Demo heuristic scorer"),
              ("Decision", out["decision"].replace("_", " ").title(),
               "Priced policy band"),
              ("Reason codes", str(len(out["reason_codes"])),
               "Grounded drivers")])
        st.markdown(f'<div class="callout">{out["analyst_summary"]}</div>',
                    unsafe_allow_html=True)
    section("Sample explained cases (out-of-time)", "")
    for case in cases:
        st.markdown(f"**{case['case'].replace('_', ' ').title()}** "
                    f"(actual fraud: {case['actual_fraud']})")
        st.markdown(f'<div class="callout">{case["analyst_summary"]}</div>',
                    unsafe_allow_html=True)

st.markdown('<div class="footer">Synthetic demonstration by Sharad Kolse. '
            'No real customer, bank or card data. Explanation layer is a '
            'deterministic grounded template; production LLM design and '
            'guardrails are documented in the repo.</div>',
            unsafe_allow_html=True)
