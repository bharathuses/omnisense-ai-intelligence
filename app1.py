import time
import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st
from core_engine import (
    init_relational_db,
    train_multimodal_models,
    score_single_customer,
    run_ai_sql_copilot,
    validate_select_only,
)
st.set_page_config(
    page_title="OmniSense AI | Multimodal Revenue & Churn Platform",
    page_icon="🧠",
    layout="wide",
)
st.title("🧠 OmniSense AI: Multimodal Revenue, NLP & Churn Intelligence")
st.caption("Relational Star-Schema DBMS (DuckDB) • Deep Learning + GBDT Ensemble • NLP Ticket Embeddings • AI SQL Copilot")
@st.cache_resource
def load_platform():
    con = duckdb.connect(":memory:")
    init_relational_db(con)
    artifacts = train_multimodal_models(con)
    return con, artifacts
con, artifacts = load_platform()
with st.sidebar:
    st.header("⚡ Live Neural + ML Simulator")
    st.write("Test real-time multimodal inference combining structured behavior + support ticket NLP:")
    sim_tenure = st.slider("Tenure (Months)", 1, 36, 4)
    sim_fee = st.selectbox("Monthly Plan (₹)", [999, 2499, 5999, 14999], index=2)
    sim_recency = st.slider("Days Since Last Activity", 1, 90, 52)
    sim_failed = st.slider("Failed Payments (Last 90d)", 0, 5, 2)
    sim_frustration = st.slider("NLP Ticket Frustration Index", 0.0, 1.0, 0.88)
    sim_ticket = st.text_area(
        "Latest Support Ticket Text",
        value="Billing overcharged twice and checkout keeps failing, considering cancelling.",
        height=85,
    )
    if st.button("Run Multimodal Inference", type="primary", use_container_width=True):
        t0 = time.perf_counter()
        score, dl_only, action, drivers = score_single_customer(
            artifacts,
            {
                "tenure_months": sim_tenure,
                "monthly_fee_inr": sim_fee,
                "total_tx": 5,
                "failed_tx": sim_failed,
                "total_spend_inr": sim_fee * max(1, sim_tenure),
                "recency_days": sim_recency,
                "ticket_count": 2,
                "nlp_frustration": sim_frustration,
                "ticket_text": sim_ticket,
            },
        )
        ms = (time.perf_counter() - t0) * 1000
        if score >= 0.65:
            st.error(f"🚨 High Churn Risk: **{score:.1%}** (Neural Net: {dl_only:.1%}) in {ms:.1f}ms")
        elif score >= 0.35:
            st.warning(f"⚠️ Moderate Risk: **{score:.1%}** (Neural Net: {dl_only:.1%}) in {ms:.1f}ms")
        else:
            st.success(f"✅ Healthy Account: **{score:.1%}** risk in {ms:.1f}ms")
        st.info(f"**Drivers:** {drivers}\n\n**Recommended Action:** {action}")
summary = con.execute("""
    SELECT
        COUNT(*) AS total_accounts,
        SUM(CASE WHEN churn_risk_score >= 0.65 THEN 1 ELSE 0 END) AS high_risk_count,
        ROUND(SUM(CASE WHEN churn_risk_score >= 0.65 THEN predicted_ltv_inr ELSE 0 END), 0) AS revenue_at_risk,
        ROUND(AVG(churn_risk_score) * 100, 1) AS avg_risk_pct
    FROM gold_scored_predictions
""").fetchone()
k1, k2, k3, k4 = st.columns(4)
k1.metric("Active DBMS Accounts", f"{summary[0]:,}")
k2.metric("High-Risk Churn Accounts", f"{summary[1]:,}", f"{summary[3]}% avg risk")
k3.metric("Revenue at Risk (LTV)", f"₹{summary[2]:,.0f}")
k4.metric("Architecture Stack", "SQL + DL + GBDT")
st.divider()
tab_bi, tab_ai, tab_dbms = st.tabs([
    "📊 Executive BI & Retention Analytics",
    "🤖 AI Text-to-SQL Copilot & Sandbox",
    "🗄️ Relational DBMS Schema Explorer",
])
with tab_bi:
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Churn Risk & Protected LTV by City")
        city_df = con.execute("""
            SELECT c.city,
                   ROUND(AVG(s.churn_risk_score) * 100, 1) AS avg_risk_pct,
                   ROUND(SUM(s.predicted_ltv_inr), 0) AS total_ltv_inr
            FROM gold_customer_360 c
            JOIN gold_scored_predictions s ON c.customer_id = s.customer_id
            GROUP BY c.city
            ORDER BY total_ltv_inr DESC
        """).df()
        fig1 = px.bar(
            city_df, x="city", y="total_ltv_inr", color="avg_risk_pct",
            color_continuous_scale="RdYlGn_r",
            labels={"city": "City", "total_ltv_inr": "Predicted LTV (₹)", "avg_risk_pct": "Avg Risk %"}
        )
        fig1.update_layout(height=360)
        st.plotly_chart(fig1, use_container_width=True)
    with c_right:
        st.subheader("NLP Frustration vs. Hybrid Churn Risk")
        scatter_df = con.execute("""
            SELECT c.plan_tier, c.avg_nlp_frustration, s.churn_risk_score, s.predicted_ltv_inr
            FROM gold_customer_360 c
            JOIN gold_scored_predictions s ON c.customer_id = s.customer_id
        """).df()
        fig2 = px.scatter(
            scatter_df, x="avg_nlp_frustration", y="churn_risk_score",
            color="plan_tier", size="predicted_ltv_inr",
            labels={"avg_nlp_frustration": "NLP Ticket Frustration Score", "churn_risk_score": "Ensemble Churn Risk"}
        )
        fig2.update_layout(height=360)
        st.plotly_chart(fig2, use_container_width=True)
    st.subheader("🎯 Priority Retention Action Queue")
    queue_df = con.execute("""
        SELECT c.customer_id, c.city, c.plan_tier, c.recency_days, c.failed_tx,
               c.avg_nlp_frustration, s.churn_risk_score, s.predicted_ltv_inr, s.retention_action
        FROM gold_customer_360 c
        JOIN gold_scored_predictions s ON c.customer_id = s.customer_id
        ORDER BY s.churn_risk_score DESC
        LIMIT 12
    """).df()
    st.dataframe(queue_df, use_container_width=True, hide_index=True)
with tab_ai:
    st.subheader("Ask the Relational Warehouse in Plain English")
    prompt = st.selectbox(
        "Select an executive query or edit the SQL directly below:",
        [
            "Show top 15 high-risk accounts and recommended retention actions",
            "Analyze churn risk and protected LTV by city",
            "Compare NLP sentiment risk and LTV across subscription plan tiers",
        ],
    )
    gen_sql, reasoning = run_ai_sql_copilot(prompt)
    st.info(f"**AI Copilot Reasoning:** {reasoning}")
    user_sql = st.text_area("Read-Only DuckDB SQL Editor", value=gen_sql, height=150)
    if st.button("▶️ Execute SQL Query"):
        ok, clean_sql = validate_select_only(user_sql)
        if not ok:
            st.error(clean_sql)
        else:
            try:
                res = con.execute(clean_sql).df()
                st.dataframe(res, use_container_width=True, hide_index=True)
            except Exception as e:
                st.error(f"SQL Error: {e}")
with tab_dbms:
    st.subheader("Normalized Relational Tables & Gold Star-Schema View")
    for table_name in ["customers", "transactions", "support_tickets", "gold_customer_360", "gold_scored_predictions"]:
        with st.expander(f"📋 `{table_name}`", expanded=(table_name == "gold_customer_360")):
            schema_df = con.execute(f"DESCRIBE {table_name}").df()[["column_name", "column_type"]]
            st.dataframe(schema_df, use_container_width=True, hide_index=True)