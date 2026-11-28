from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from src.model import build_customer_features, segment_customers, recommend_products

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "transactions.csv"

st.set_page_config(page_title="Customer Segmentation & Recommendations", page_icon="🎯", layout="wide")
st.title("🎯 Customer Segmentation and Recommendation Model")
st.caption("RFM-based customer groups with popularity-based product recommendations.")

@st.cache_data
def load_data():
    if not DATA.exists():
        st.error("Dataset missing: add data/transactions.csv to the project.")
        st.stop()
    return pd.read_csv(DATA)

try:
    tx = load_data()
    tx["purchase_date"] = pd.to_datetime(tx["purchase_date"], errors="coerce")
    rfm = build_customer_features(tx)
    segmented = segment_customers(rfm)
except Exception as exc:
    st.error(f"Unable to load or process project data: {exc}")
    st.stop()

summary = segmented.groupby("segment", as_index=False).agg(
    Customers=("customer_id", "count"),
    Average_Spend=("monetary", "mean"),
    Average_Orders=("frequency", "mean"),
    Average_Recency=("recency", "mean"),
).round(2)

a, b, c = st.columns(3)
a.metric("Customers", f"{len(segmented):,}")
b.metric("Transactions", f"{len(tx):,}")
c.metric("Total Revenue", f"${tx['amount'].sum():,.2f}")

st.subheader("Customer Segment Overview")
fig = px.bar(summary, x="segment", y="Customers", color="segment",
             title="Number of Customers in Each Segment", text_auto=True)
fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Customers")
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    fig = px.scatter(segmented, x="frequency", y="monetary", color="segment",
                     hover_data=["customer_id", "recency"], title="Customer Value Map",
                     labels={"frequency": "Number of Orders", "monetary": "Total Spend ($)"})
    st.plotly_chart(fig, use_container_width=True)
with right:
    fig = px.bar(summary, x="segment", y="Average_Spend", color="segment",
                 title="Average Spend by Segment", text_auto=".2s")
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Average spend ($)")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Customer Segments")
st.dataframe(segmented.sort_values("monetary", ascending=False),
             use_container_width=True, hide_index=True)

st.subheader("Personalized Product Recommendations")
customer_ids = sorted(tx["customer_id"].astype(str).unique())
selected = st.selectbox("Choose a customer", customer_ids)
recommendations = recommend_products(tx, selected, top_n=5)
st.write(f"Recommendations for **{selected}**")
st.dataframe(recommendations, use_container_width=True, hide_index=True)

st.download_button("Download customer segments CSV",
                   segmented.to_csv(index=False).encode("utf-8"),
                   "customer_segments.csv", "text/csv")
st.caption("Educational demo using synthetic transaction data. Recommendations are popularity-based, not a production-grade recommender.")
