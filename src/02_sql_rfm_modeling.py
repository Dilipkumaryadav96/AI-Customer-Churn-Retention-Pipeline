import sqlite3
import pandas as pd

print("🗄️ Connecting to SQLite Database...")
conn = sqlite3.connect("data/ecommerce_churn.db")

with open("sql/rfm_churn_analysis.sql", "r") as f:
    sql_query = f.read()

print("⚙️ Running SQL RFM & Customer Segmentation Query...")
df_customers = pd.read_sql_query(sql_query, conn)

# Naya table 'dim_customers_rfm' database mein save karna
df_customers.to_sql("dim_customers_rfm", conn, if_exists="replace", index=False)
df_customers.to_csv("data/processed/customer_rfm_segments.csv", index=False)
conn.close()

print("\n✅ SQL Modeling Complete! Table 'dim_customers_rfm' created.")
print("\n📊 Customer Segment Breakdown:")
summary = (
    df_customers.groupby("customer_segment")
    .agg(
        Customers=("customer_id", "count"),
        Total_Revenue=("total_spend", "sum"),
        Avg_Failure_Pct=("failure_rate_pct", "mean"),
    )
    .round(2)
)
print(summary)

churn_rev = df_customers[df_customers["is_churned"] == 1]["total_spend"].sum()
print(f"\n⚠️ Total Revenue at Risk / Churned: ₹{churn_rev:,.2f}")
