"""Streamlit dashboard. Talks only to the read-only API (never to the database)."""
import os

import pandas as pd
import streamlit as st

from riskplatform.dashboard import views
from riskplatform.dashboard.client import ApiClient, ApiError

st.set_page_config(page_title="Financial Risk & Predictive Analytics", layout="wide")
API_URL = st.sidebar.text_input("API URL", os.environ.get("API_URL", "http://127.0.0.1:8000"))
if st.sidebar.button("Refresh data"):
    st.cache_data.clear()
st.sidebar.caption("All numbers are precomputed offline and served read-only. Research model; not for trading or capital decisions.")


@st.cache_data(ttl=60, show_spinner=False)
def fetch(path: str, params_key: str = "", allow_404: bool = False):
    params = dict(p.split("=", 1) for p in params_key.split("&") if p) or None
    try:
        return True, ApiClient(API_URL).get(path, params, allow_404=allow_404)
    except ApiError as exc:
        return False, str(exc)


def need(path: str, params_key: str = "", allow_404: bool = False):
    ok, data = fetch(path, params_key, allow_404)
    if not ok:
        st.error(data)
        st.stop()
    return data


st.title("Financial Risk & Predictive Analytics")
health = need("/health")
if health.get("status") != "ok":
    st.error("The API is up but its database is unavailable.")
    st.stop()

tab_over, tab_models, tab_overlay, tab_risk, tab_data = st.tabs(
    ["Overview", "Model comparison", "Decision overlay", "Risk & stress", "Data & governance"])

# ------------------------------------------------------------------ Overview
with tab_over:
    sig = need("/v1/signal/latest", allow_404=True)
    if sig is None:
        st.info("No production signal yet. After the final holdout has been evaluated, run `riskplatform score`.")
    else:
        v = views.signal_view(sig)
        c1, c2, c3 = st.columns(3)
        c1.metric(f"P(elevated 5-day volatility), as of {v['as_of']}", v["probability_text"],
                  f"{v['delta_pp']:+.0f} pp vs base rate {v['base_text']}", delta_color="off")
        c2.metric("Relative to base rate", v["relative_text"])
        c3.metric("Model", v["model"], f"trained through {v['trained_through']}", delta_color="off")
        st.caption(v["description"])
        st.caption(v["caveat"])
    mc = need("/v1/results/model_comparison", allow_404=True)
    if mc:
        st.subheader("What the evidence says")
        for line in mc["executive_summary"]:
            st.markdown(f"- {line}")
    feats = need("/v1/features/latest")
    with st.expander(f"Current feature values (as of {feats['as_of_date']})"):
        st.dataframe(views.features_df(feats), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ Model comparison
with tab_models:
    if not mc:
        st.info("Run `riskplatform report --publish` to populate this page.")
    else:
        qs = sorted(mc["by_quantile"])
        q = st.radio("Label definition (threshold quantile)", qs, horizontal=True,
                     index=qs.index(f"{mc['primary_quantile']:.2f}") if f"{mc['primary_quantile']:.2f}" in qs else 0)
        fm = views.fold_mean_df(mc, q)
        st.subheader("Fold-averaged metrics (each test year weighted equally)")
        st.dataframe(fm, use_container_width=True, hide_index=True)
        st.bar_chart(fm.set_index("model")["pr_auc"])
        st.subheader("PR-AUC by test year")
        st.line_chart(views.per_fold_pr_auc_df(mc, q))
        st.subheader("Pre-declared comparisons (Holm-adjusted)")
        st.dataframe(views.tests_df(mc, q), use_container_width=True, hide_index=True)
        g = views.tests_df(mc, q, garch=True)
        if not g.empty:
            st.caption("GARCH comparison family (added after the first results were seen)")
            st.dataframe(g, use_container_width=True, hide_index=True)
        st.subheader("Hypothesis scorecard")
        st.dataframe(views.scorecard_df(mc), use_container_width=True, hide_index=True)
        st.subheader("Out-of-sample predictions")
        models = need("/v1/models")
        names = sorted({m["name"] for m in models if m["purpose"] in ("walk_forward", "final_holdout")})
        if names:
            col1, col2 = st.columns(2)
            model = col1.selectbox("Model", names, index=names.index("random_forest") if "random_forest" in names else 0)
            purpose = col2.selectbox("Period", ["walk_forward", "final_holdout"])
            pr = need("/v1/predictions", f"model={model}&purpose={purpose}&limit=5000")
            pdf = views.predictions_df(pr)
            if pdf.empty:
                st.info("No predictions for that selection.")
            else:
                st.line_chart(pdf)
                st.caption("Probability is the model's forecast; 'actual' is 1 when volatility really was elevated.")

# ------------------------------------------------------------------ Overlay
with tab_overlay:
    ov = need("/v1/results/overlay", allow_404=True)
    if not ov:
        st.info("Run `riskplatform report --publish` to populate this page.")
    else:
        st.caption(f"Net of costs, {ov['window'][0]} to {ov['window'][1]}. A position decided at the close of day t is applied two days later.")
        cum = views.overlay_cumulative_df(ov)
        if not cum.empty:
            st.subheader("Growth of $1")
            st.line_chart(cum)
        st.subheader("Performance")
        st.dataframe(views.overlay_performance_df(ov), use_container_width=True)
        st.subheader("Sharpe differences vs baselines (95% block bootstrap, Holm within family)")
        st.dataframe(pd.DataFrame(ov["tests"]), use_container_width=True, hide_index=True)
        st.subheader("Stress episodes")
        st.dataframe(pd.DataFrame(ov["episodes"]), use_container_width=True, hide_index=True)
        st.subheader("Sensitivity of net Sharpe")
        sens = pd.DataFrame(ov["sensitivity"])
        lag = st.selectbox("Execution lag (days)", sorted(sens["lag"].unique()), index=len(sens["lag"].unique()) - 1)
        st.dataframe(sens[sens["lag"] == lag], use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ Risk
with tab_risk:
    rk = need("/v1/results/risk", allow_404=True)
    if not rk:
        st.info("Run `riskplatform report --publish` to populate this page.")
    else:
        st.caption(f"Portfolio {rk['portfolio']}, {rk['coverage'][0]} to {rk['coverage'][1]}")
        st.subheader("VaR / ES backtest")
        st.dataframe(views.backtest_df(rk), use_container_width=True, hide_index=True)
        st.subheader("Basel traffic light, 99% VaR (share of rolling 250-day windows)")
        st.bar_chart(views.basel_df(rk))
        st.subheader("Historical replays")
        st.dataframe(pd.DataFrame(rk["replays"]), use_container_width=True, hide_index=True)
        st.subheader("Hypothetical shocks")
        st.dataframe(views.joint_shocks_df(rk), use_container_width=True, hide_index=True)
        s, m = rk["stress"], rk["monte_carlo"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Gaussian 1-day 99% VaR", f"{s['baseline']['var']:.2%}", f"stressed {s['stressed']['var']:.2%}", delta_color="off")
        c2.metric("Gaussian 1-day 99% ES", f"{s['baseline']['es']:.2%}", f"stressed {s['stressed']['es']:.2%}", delta_color="off")
        c3.metric(f"GARCH Monte Carlo {m['horizon']}-day VaR99", f"{m['var']:.2%}", f"{m['paths']:,} paths in {m['seconds']:.2f}s", delta_color="off")

# ------------------------------------------------------------------ Data & governance
with tab_data:
    dq = need("/v1/results/data_quality", allow_404=True)
    if dq:
        st.metric("Data-quality checks not passed", f"{dq['n_failed']} of {dq['n_checks']}")
        st.dataframe(pd.DataFrame(dq["failed"]), use_container_width=True, hide_index=True)
        st.caption(f"Price coverage: {dq['price_coverage'][0]} to {dq['price_coverage'][1]}")
    fz = need("/v1/results/freeze", allow_404=True)
    if fz:
        st.subheader("Design freeze")
        st.write(f"freeze id `{fz['freeze_id'][:16]}`, commit `{str(fz['git_sha'])[:10]}`, created {fz['created_utc']}; "
                 f"holdout from {fz['holdout_start']} {'evaluated' if fz['holdout_evaluated'] else 'not yet evaluated'}.")
        for k, text in fz["hypotheses"].items():
            st.markdown(f"- **{k}** {text}")
    else:
        st.info("The design has not been frozen yet.")
    st.subheader("Published results")
    st.dataframe(pd.DataFrame(need("/v1/results")), use_container_width=True, hide_index=True)
