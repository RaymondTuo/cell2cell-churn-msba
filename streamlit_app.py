"""
Cell2Cell Churn Prediction Dashboard
=====================================
Reads predictions from RDS (<YOUR_DATABASE_NAME_HERE> database, churn_predictions table)
and presents an interactive dashboard powered by Streamlit.

To run on SageMaker:
    !pip install streamlit pymysql sqlalchemy --quiet
    !streamlit run streamlit_app.py --server.port 8501 --server.headless true &
Then open:
    https://<notebook-name>.notebook.us-east-1.sagemaker.aws/proxy/8501/
"""

import io
import os
import urllib.request

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import streamlit as st
from sqlalchemy import create_engine, text

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cell2Cell Churn Dashboard",
    page_icon="📡",
    layout="wide",
)

# ── RDS connection settings ───────────────────────────────────────────────────
RDS_HOST     = "<YOUR_RDS_ENDPOINT_HERE>"        # e.g. your-db.xxxxxx.us-east-1.rds.amazonaws.com
RDS_PORT     = 3306
RDS_DB       = "<YOUR_DATABASE_NAME_HERE>"       # e.g. cell2cell
RDS_USER     = "<YOUR_DB_USERNAME_HERE>"         # e.g. admin
RDS_PASSWORD = "<YOUR_DB_PASSWORD_HERE>"         # NEVER commit the real password
RDS_SSL_CA   = "./global-bundle.pem"

# ── Download SSL cert if missing ──────────────────────────────────────────────
SSL_CA_URL = "https://truststore.pki.rds.amazonaws.com/global/global-bundle.pem"
if not os.path.exists(RDS_SSL_CA):
    urllib.request.urlretrieve(SSL_CA_URL, RDS_SSL_CA)

# ── Load data from RDS ────────────────────────────────────────────────────────
@st.cache_data(ttl=300)   # refresh every 5 minutes
def load_predictions():
    engine = create_engine(
        f"mysql+pymysql://{RDS_USER}:{RDS_PASSWORD}@{RDS_HOST}:{RDS_PORT}/{RDS_DB}",
        connect_args={"ssl": {"ca": RDS_SSL_CA, "check_hostname": True}},
    )
    with engine.connect() as conn:
        df = pd.read_sql("SELECT * FROM churn_predictions", conn)
    return df

# ── S3 settings (for Revenue) ─────────────────────────────────────────────────
S3_BUCKET   = "<YOUR_S3_BUCKET_NAME_HERE>"       # e.g. my-project-bucket
S3_DATA_KEY = "cell2cell_data.csv"

@st.cache_data(ttl=3600)
def load_revenue():
    """Pull Customer + Revenue from S3 and return as a lookup Series."""
    try:
        import boto3
        s3  = boto3.client("s3")
        obj = s3.get_object(Bucket=S3_BUCKET, Key=S3_DATA_KEY)
        raw = pd.read_csv(io.BytesIO(obj["Body"].read()),
                          usecols=["Customer", "Revenue"])
        return raw.set_index("Customer")["Revenue"]
    except Exception:
        return None   # graceful fallback if S3 unavailable

# ── Helpers ───────────────────────────────────────────────────────────────────
def risk_label(prob):
    if prob >= 0.75:
        return "🔴 High"
    elif prob >= 0.50:
        return "🟠 Medium"
    elif prob >= 0.25:
        return "🟡 Low"
    else:
        return "🟢 Very Low"

def fmt_pct(val):
    return f"{val:.1%}"

# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

st.title("📡 Cell2Cell Churn Prediction Dashboard")
st.caption("XGBoost model predictions — holdout set (8,000 customers)")

# ── Load ──────────────────────────────────────────────────────────────────────
with st.spinner("Loading predictions from RDS..."):
    try:
        df = load_predictions()
    except Exception as e:
        st.error(f"Could not connect to RDS: {e}")
        st.stop()

df["risk"] = df["pred_prob_xgb"].apply(risk_label)

# ── Join Revenue from S3 ──────────────────────────────────────────────────────
revenue_series = load_revenue()
if revenue_series is not None:
    df["Revenue"] = df["Customer"].map(revenue_series)
else:
    df["Revenue"] = None

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — Filters
# ══════════════════════════════════════════════════════════════════════════════
st.sidebar.header("🔧 Filters")

threshold = st.sidebar.slider(
    "Churn probability threshold",
    min_value=0.0, max_value=1.0, value=0.5, step=0.05,
    help="Customers above this threshold are flagged as predicted churners."
)

risk_filter = st.sidebar.multiselect(
    "Risk tier",
    options=["🔴 High", "🟠 Medium", "🟡 Low", "🟢 Very Low"],
    default=["🔴 High", "🟠 Medium", "🟡 Low", "🟢 Very Low"],
)

top_n = st.sidebar.slider(
    "Top N at-risk customers to display",
    min_value=10, max_value=200, value=50, step=10,
)

st.sidebar.divider()
st.sidebar.caption("Data refreshes every 5 minutes from RDS.")
if st.sidebar.button("🔄 Refresh now"):
    st.cache_data.clear()
    st.rerun()

# ── Apply filters ─────────────────────────────────────────────────────────────
df_filtered = df[df["risk"].isin(risk_filter)].copy()

# ══════════════════════════════════════════════════════════════════════════════
# ROW 1 — KPI Metrics
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("📊 Summary")

total        = len(df)
pred_churners = int((df["pred_prob_xgb"] >= threshold).sum())
actual_churners = int(df["actual_churn"].sum())
avg_prob     = df["pred_prob_xgb"].mean()
high_risk    = int((df["pred_prob_xgb"] >= 0.75).sum())

# Revenue at Risk = sum of monthly revenue for predicted churners
if df["Revenue"].notna().any():
    rev_at_risk = df.loc[df["pred_prob_xgb"] >= threshold, "Revenue"].sum()
    rev_str     = f"${rev_at_risk:,.0f}"
    rev_delta   = f"{rev_at_risk / df['Revenue'].sum():.1%} of total revenue"
else:
    rev_str   = "N/A"
    rev_delta = "S3 data unavailable"

col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("Total Customers",        f"{total:,}")
col2.metric("Predicted Churners",     f"{pred_churners:,}",
            delta=f"{pred_churners/total:.1%} of total")
col3.metric("Actual Churners",        f"{actual_churners:,}",
            delta=f"{actual_churners/total:.1%} of total")
col4.metric("Avg Churn Probability",  fmt_pct(avg_prob))
col5.metric("High-Risk Customers",    f"{high_risk:,}",
            delta="≥ 75% prob", delta_color="inverse")
col6.metric("Revenue at Risk (Mo.)",  rev_str,
            delta=rev_delta, delta_color="inverse")

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# ROW 2 — Distribution + Risk Breakdown
# ══════════════════════════════════════════════════════════════════════════════
col_left, col_right = st.columns([3, 2])

with col_left:
    st.subheader("Churn Probability Distribution")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["pred_prob_xgb"], bins=40, color="steelblue",
            edgecolor="white", alpha=0.85)
    ax.axvline(threshold, color="red", linestyle="--", linewidth=1.5,
               label=f"Threshold = {threshold:.2f}")
    ax.set_xlabel("Predicted Churn Probability")
    ax.set_ylabel("Number of Customers")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with col_right:
    st.subheader("Risk Tier Breakdown")
    tier_counts = df["risk"].value_counts().reindex(
        ["🔴 High", "🟠 Medium", "🟡 Low", "🟢 Very Low"], fill_value=0
    )
    tier_colors = ["#e74c3c", "#e67e22", "#f1c40f", "#2ecc71"]

    fig2, ax2 = plt.subplots(figsize=(5, 4))
    bars = ax2.barh(tier_counts.index, tier_counts.values,
                    color=tier_colors, edgecolor="white")
    ax2.bar_label(bars, fmt="%d", padding=4, fontsize=10)
    ax2.set_xlabel("Number of Customers")
    ax2.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# ROW 3 — Model Performance
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("🎯 Model Performance (XGBoost — Holdout Set)")

from sklearn.metrics import (roc_auc_score, accuracy_score, precision_score,
                              recall_score, f1_score, roc_curve, confusion_matrix)

y_true  = df["actual_churn"].values
y_prob  = df["pred_prob_xgb"].values
y_pred  = (y_prob >= threshold).astype(int)

auc  = roc_auc_score(y_true, y_prob)
acc  = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, zero_division=0)
rec  = recall_score(y_true, y_pred, zero_division=0)
f1   = f1_score(y_true, y_pred, zero_division=0)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("AUC",       f"{auc:.4f}")
m2.metric("Accuracy",  f"{acc:.4f}")
m3.metric("Precision", f"{prec:.4f}")
m4.metric("Recall",    f"{rec:.4f}")
m5.metric("F1 Score",  f"{f1:.4f}")

col_roc, col_cm = st.columns(2)

with col_roc:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig3, ax3 = plt.subplots(figsize=(5, 4))
    ax3.plot(fpr, tpr, color="darkorange", linewidth=2,
             label=f"XGBoost (AUC = {auc:.4f})")
    ax3.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.5)
    ax3.set_xlabel("False Positive Rate")
    ax3.set_ylabel("True Positive Rate")
    ax3.set_title("ROC Curve")
    ax3.legend(fontsize=9)
    ax3.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close()

with col_cm:
    cm = confusion_matrix(y_true, y_pred)
    fig4, ax4 = plt.subplots(figsize=(5, 4))
    im = ax4.imshow(cm, cmap="Blues")
    ax4.set_xticks([0, 1]); ax4.set_yticks([0, 1])
    ax4.set_xticklabels(["Pred: No Churn", "Pred: Churn"])
    ax4.set_yticklabels(["Actual: No Churn", "Actual: Churn"])
    for i in range(2):
        for j in range(2):
            ax4.text(j, i, f"{cm[i,j]:,}", ha="center", va="center",
                     fontsize=14, color="black")
    ax4.set_title(f"Confusion Matrix (threshold = {threshold:.2f})")
    plt.colorbar(im, ax=ax4)
    plt.tight_layout()
    st.pyplot(fig4)
    plt.close()

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# ROW 4 — Top At-Risk Customers Table
# ══════════════════════════════════════════════════════════════════════════════
st.subheader(f"⚠️ Top {top_n} At-Risk Customers")
st.caption("Sorted by predicted churn probability (highest first)")

top_at_risk = (
    df_filtered
    .sort_values("pred_prob_xgb", ascending=False)
    .head(top_n)
    [["Customer", "pred_prob_xgb", "pred_class_xgb", "actual_churn", "risk"]]
    .rename(columns={
        "Customer":       "Customer ID",
        "pred_prob_xgb":  "Churn Probability",
        "pred_class_xgb": "Predicted Churn",
        "actual_churn":   "Actual Churn",
        "risk":           "Risk Tier",
    })
    .reset_index(drop=True)
)
top_at_risk.index += 1
top_at_risk["Churn Probability"] = top_at_risk["Churn Probability"].map(
    lambda x: f"{x:.1%}"
)
top_at_risk["Predicted Churn"] = top_at_risk["Predicted Churn"].map(
    {1: "✅ Yes", 0: "No"}
)
top_at_risk["Actual Churn"] = top_at_risk["Actual Churn"].map(
    {1: "✅ Yes", 0: "No"}
)

st.dataframe(top_at_risk, use_container_width=True, height=400)

csv = (
    df.sort_values("pred_prob_xgb", ascending=False)
    .to_csv(index=False)
    .encode("utf-8")
)
st.download_button(
    "⬇️ Download all predictions as CSV",
    data=csv,
    file_name="churn_predictions.csv",
    mime="text/csv",
)

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# ROW 5 — Customer Lookup
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("🔍 Customer Lookup")

customer_input = st.text_input(
    "Enter Customer ID",
    placeholder="e.g. 3000001",
)

if customer_input.strip():
    try:
        cid = int(customer_input.strip())
        match = df[df["Customer"] == cid]
        if len(match) == 0:
            st.warning(f"Customer {cid} not found in the holdout set.")
        else:
            row = match.iloc[0]
            prob = row["pred_prob_xgb"]
            tier = row["risk"]

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Customer ID",        str(int(row["Customer"])))
            r2.metric("Churn Probability",  fmt_pct(prob))
            r3.metric("Risk Tier",          tier)
            r4.metric("Actual Churn",
                       "Yes ✅" if row["actual_churn"] == 1 else "No")

            # Gauge-style probability bar
            fig5, ax5 = plt.subplots(figsize=(6, 1.2))
            ax5.barh([""], [1], color="#ecf0f1", height=0.4)
            bar_color = (
                "#e74c3c" if prob >= 0.75 else
                "#e67e22" if prob >= 0.50 else
                "#f1c40f" if prob >= 0.25 else
                "#2ecc71"
            )
            ax5.barh([""], [prob], color=bar_color, height=0.4)
            ax5.axvline(threshold, color="red", linestyle="--",
                        linewidth=1.2, label=f"Threshold={threshold:.2f}")
            ax5.set_xlim(0, 1)
            ax5.set_xlabel("Churn Probability")
            ax5.set_title(f"Customer {cid} — Churn Probability: {prob:.1%}")
            ax5.legend(fontsize=8)
            ax5.spines[["top", "right", "left"]].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig5)
            plt.close()

    except ValueError:
        st.error("Please enter a valid numeric Customer ID.")
