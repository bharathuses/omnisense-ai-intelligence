import re
import duckdb
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
TICKET_TEMPLATES = [
    ("Billing overcharged twice this month, very frustrated with support", 0.92),
    ("App crashes constantly on checkout, switching to competitor", 0.95),
    ("Delivery delayed by 5 days with zero tracking updates", 0.85),
    ("Unable to cancel subscription, worst customer experience", 0.96),
    ("Refund still pending after two weeks, need urgent escalation", 0.88),
    ("Minor UI lag on dashboard but overall works fine", 0.35),
    ("Asked question about invoice download, resolved quickly", 0.12),
    ("Love the new analytics features and fast UPI checkout", 0.05),
    ("Upgraded to annual plan, great value for our team", 0.04),
    ("Smooth onboarding and responsive support agent", 0.08),
]
def init_relational_db(con: duckdb.DuckDBPyConnection):
    rng = np.random.default_rng(42)
    n_cust = 320
    cities = ["Hyderabad", "Bengaluru", "Mumbai", "Delhi", "Chennai", "Pune"]
    plans = ["Starter", "Growth", "Pro", "Enterprise"]
    customers = pd.DataFrame({
        "customer_id": [f"CUST-{1000 + i}" for i in range(n_cust)],
        "city": rng.choice(cities, size=n_cust, p=[0.25, 0.25, 0.18, 0.14, 0.10, 0.08]),
        "plan_tier": rng.choice(plans, size=n_cust, p=[0.35, 0.30, 0.22, 0.13]),
        "tenure_months": rng.integers(1, 36, size=n_cust),
        "monthly_fee_inr": rng.choice([999, 2499, 5999, 14999], size=n_cust, p=[0.35, 0.30, 0.22, 0.13]),
    })
    tx_rows = []
    for cid, fee in zip(customers["customer_id"], customers["monthly_fee_inr"]):
        n_tx = int(rng.integers(2, 10))
        for _ in range(n_tx):
            days_ago = int(rng.integers(1, 120))
            tx_rows.append({
                "tx_id": f"TX-{len(tx_rows) + 10000}",
                "customer_id": cid,
                "tx_date": datetime(2026, 12, 1) - timedelta(days=days_ago),
                "amount_inr": float(np.round(fee * rng.uniform(0.7, 1.8), 2)),
                "status": rng.choice(["Success", "Success", "Success", "Failed"], p=[0.84, 0.06, 0.04, 0.06]),
            })
    transactions = pd.DataFrame(tx_rows)
    ticket_rows = []
    for cid in customers["customer_id"]:
        n_tix = int(rng.choice([0, 1, 2, 3], p=[0.35, 0.35, 0.20, 0.10]))
        for _ in range(n_tix):
            text, base_frustration = TICKET_TEMPLATES[int(rng.integers(0, len(TICKET_TEMPLATES)))]
            ticket_rows.append({
                "ticket_id": f"TCK-{5000 + len(ticket_rows)}",
                "customer_id": cid,
                "ticket_text": text,
                "frustration_label": float(np.clip(base_frustration + rng.normal(0, 0.04), 0.01, 0.99)),
            })
    support_tickets = pd.DataFrame(ticket_rows)
    con.register("df_cust", customers)
    con.register("df_tx", transactions)
    con.register("df_tix", support_tickets)
    con.execute("CREATE OR REPLACE TABLE customers AS SELECT * FROM df_cust")
    con.execute("CREATE OR REPLACE TABLE transactions AS SELECT * FROM df_tx")
    con.execute("CREATE OR REPLACE TABLE support_tickets AS SELECT * FROM df_tix")
    con.execute("""
        CREATE OR REPLACE VIEW gold_customer_360 AS
        WITH tx_agg AS (
            SELECT
                customer_id,
                COUNT(*) AS total_tx,
                SUM(CASE WHEN status = 'Failed' THEN 1 ELSE 0 END) AS failed_tx,
                ROUND(SUM(CASE WHEN status = 'Success' THEN amount_inr ELSE 0 END), 2) AS total_spend_inr,
                COALESCE(DATE_DIFF('day', MAX(tx_date), TIMESTAMP '2026-12-01'), 90) AS recency_days
            FROM transactions
            GROUP BY customer_id
        ),
        tix_agg AS (
            SELECT
                customer_id,
                COUNT(*) AS ticket_count,
                ROUND(AVG(frustration_label), 3) AS avg_nlp_frustration,
                STRING_AGG(ticket_text, ' | ') AS combined_tickets
            FROM support_tickets
            GROUP BY customer_id
        )
        SELECT
            c.customer_id,
            c.city,
            c.plan_tier,
            c.tenure_months,
            c.monthly_fee_inr,
            COALESCE(tx.total_tx, 0) AS total_tx,
            COALESCE(tx.failed_tx, 0) AS failed_tx,
            COALESCE(tx.total_spend_inr, 0.0) AS total_spend_inr,
            COALESCE(tx.recency_days, 90) AS recency_days,
            COALESCE(tk.ticket_count, 0) AS ticket_count,
            COALESCE(tk.avg_nlp_frustration, 0.10) AS avg_nlp_frustration,
            COALESCE(tk.combined_tickets, 'No support issues reported') AS combined_tickets
        FROM customers c
        LEFT JOIN tx_agg tx ON c.customer_id = tx.customer_id
        LEFT JOIN tix_agg tk ON c.customer_id = tk.customer_id;
    """)
def train_multimodal_models(con: duckdb.DuckDBPyConnection):
    df = con.execute("SELECT * FROM gold_customer_360").df()
    vectorizer = TfidfVectorizer(max_features=60, stop_words="english")
    tfidf_mat = vectorizer.fit_transform(df["combined_tickets"])
    svd = TruncatedSVD(n_components=4, random_state=42)
    nlp_embeddings = svd.fit_transform(tfidf_mat)
    for idx in range(4):
        df[f"nlp_emb_{idx}"] = nlp_embeddings[:, idx]
    feature_cols = [
        "tenure_months", "monthly_fee_inr", "total_tx", "failed_tx",
        "total_spend_inr", "recency_days", "ticket_count", "avg_nlp_frustration",
        "nlp_emb_0", "nlp_emb_1", "nlp_emb_2", "nlp_emb_3"
    ]
    rng = np.random.default_rng(42)
    logit = (
        -2.4
        + 0.045 * df["recency_days"]
        + 0.65 * df["failed_tx"]
        + 2.8 * df["avg_nlp_frustration"]
        - 0.05 * df["tenure_months"]
        + rng.normal(0, 0.35, size=len(df))
    )
    prob = 1 / (1 + np.exp(-logit))
    y = (prob > 0.52).astype(int)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[feature_cols])
    mlp_dl = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300, random_state=42)
    gb_ml = GradientBoostingClassifier(n_estimators=80, max_depth=3, random_state=42)
    mlp_dl.fit(X_scaled, y)
    gb_ml.fit(X_scaled, y)
    dl_probs = mlp_dl.predict_proba(X_scaled)[:, 1]
    ml_probs = gb_ml.predict_proba(X_scaled)[:, 1]
    df["churn_risk_score"] = np.round(0.5 * dl_probs + 0.5 * ml_probs, 3)
    df["predicted_ltv_inr"] = np.round(df["monthly_fee_inr"] * np.maximum(1, 18 * (1 - df["churn_risk_score"])), 0)
    df["retention_action"] = np.where(
        df["churn_risk_score"] >= 0.65, "20% Loyalty Credit + CSM Call",
        np.where(df["churn_risk_score"] >= 0.35, "Automated In-App Offer", "Healthy - Upsell Target")
    )
    con.register("df_scored", df[["customer_id", "churn_risk_score", "predicted_ltv_inr", "retention_action"]])
    con.execute("CREATE OR REPLACE TABLE gold_scored_predictions AS SELECT * FROM df_scored")
    return {
        "vectorizer": vectorizer,
        "svd": svd,
        "scaler": scaler,
        "mlp_dl": mlp_dl,
        "gb_ml": gb_ml,
        "feature_cols": feature_cols,
    }
def score_single_customer(artifacts: dict, payload: dict) -> tuple[float, float, str, str]:
    tfidf_vec = artifacts["vectorizer"].transform([payload["ticket_text"]])
    emb = artifacts["svd"].transform(tfidf_vec)[0]
    row = pd.DataFrame([{
        "tenure_months": payload["tenure_months"],
        "monthly_fee_inr": payload["monthly_fee_inr"],
        "total_tx": payload["total_tx"],
        "failed_tx": payload["failed_tx"],
        "total_spend_inr": payload["total_spend_inr"],
        "recency_days": payload["recency_days"],
        "ticket_count": payload["ticket_count"],
        "avg_nlp_frustration": payload["nlp_frustration"],
        "nlp_emb_0": emb[0],
        "nlp_emb_1": emb[1],
        "nlp_emb_2": emb[2],
        "nlp_emb_3": emb[3],
    }])[artifacts["feature_cols"]]
    X_s = artifacts["scaler"].transform(row)
    p_dl = float(artifacts["mlp_dl"].predict_proba(X_s)[0][1])
    p_ml = float(artifacts["gb_ml"].predict_proba(X_s)[0][1])
    score = round(0.5 * p_dl + 0.5 * p_ml, 3)
    reasons = []
    if payload["nlp_frustration"] >= 0.7:
        reasons.append("High NLP Ticket Frustration")
    if payload["recency_days"] >= 45:
        reasons.append(f"Inactive ({payload['recency_days']}d)")
    if payload["failed_tx"] >= 2:
        reasons.append(f"{payload['failed_tx']} Failed Payments")
    driver_str = " + ".join(reasons) if reasons else "Strong Engagement & Payment Health"
    if score >= 0.65:
        action = "20% Loyalty Credit + Priority CSM Call"
    elif score >= 0.35:
        action = "Automated 10% Renewal Incentive"
    else:
        action = "Healthy — Eligible for Plan Upgrade"
    return score, round(p_dl, 3), action, driver_str
def run_ai_sql_copilot(question: str) -> tuple[str, str]:
    q = question.lower()
    if "city" in q or "region" in q:
        return (
            """SELECT c.city, COUNT(*) AS customers,
       ROUND(AVG(s.churn_risk_score) * 100, 1) AS avg_churn_risk_pct,
       ROUND(SUM(s.predicted_ltv_inr), 0) AS protected_ltv_inr
FROM gold_customer_360 c
JOIN gold_scored_predictions s ON c.customer_id = s.customer_id
GROUP BY c.city
ORDER BY protected_ltv_inr DESC;""",
            "Joined relational `gold_customer_360` with `gold_scored_predictions` to rank cities by protected LTV and churn risk."
        )
    if "plan" in q or "tier" in q or "segment" in q:
        return (
            """SELECT c.plan_tier, COUNT(*) AS accounts,
       SUM(CASE WHEN s.churn_risk_score >= 0.65 THEN 1 ELSE 0 END) AS high_risk_accounts,
       ROUND(AVG(c.avg_nlp_frustration), 2) AS avg_nlp_sentiment_risk,
       ROUND(SUM(s.predicted_ltv_inr), 0) AS total_ltv_inr
FROM gold_customer_360 c
JOIN gold_scored_predictions s ON c.customer_id = s.customer_id
GROUP BY c.plan_tier
ORDER BY total_ltv_inr DESC;""",
            "Aggregated NLP frustration scores and high-risk churn counts across subscription tiers."
        )
    return (
        """SELECT c.customer_id, c.city, c.plan_tier, c.recency_days,
       c.failed_tx, c.avg_nlp_frustration, s.churn_risk_score,
       s.predicted_ltv_inr, s.retention_action
FROM gold_customer_360 c
JOIN gold_scored_predictions s ON c.customer_id = s.customer_id
ORDER BY s.churn_risk_score DESC
LIMIT 15;""",
        "Retrieved top 15 at-risk accounts ranked by hybrid Deep Learning + GBDT churn score with automated retention actions."
    )
def validate_select_only(sql: str) -> tuple[bool, str]:
    clean = sql.strip().rstrip(";")
    if re.search(r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|CREATE|REPLACE)\b", clean, re.I):
        return False, "Read-Only DBMS Guardrail: Write/DDL statements are blocked."
    if not re.match(r"^(SELECT|WITH)\b", clean, re.I):
        return False, "Query must begin with SELECT or WITH."
    return True, clean