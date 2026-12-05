import sqlite3
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from google import genai
import json
import time
import os
import streamlit as st

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
try:
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
except (KeyError, FileNotFoundError):
    pass
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing")

print("🤖 Step 5: Loading RFM Customer Data from SQLite...")
conn = sqlite3.connect("data/ecommerce_churn.db")
df = pd.read_sql_query("SELECT * FROM dim_customers_rfm", conn)

# 1. Predictive Machine Learning (XGBoost Churn Risk Score)
print("📈 Training XGBoost Churn Prediction Model...")
features = [
    "total_orders",
    "failed_orders",
    "total_spend",
    "avg_order_value",
    "failure_rate_pct",
]
X = df[features]
y = df["is_churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    random_state=42,
    eval_metric="logloss",
)
model.fit(X_train, y_train)

acc = accuracy_score(y_test, model.predict(X_test)) * 100
print(f"🎯 Model Accuracy: {acc:.2f}%")

# Har customer ko 0 se 100% tak Churn Risk Score dena
df["churn_risk_score"] = np.round(model.predict_proba(X)[:, 1] * 100, 1)

# 2. Generative AI (Gemini) se High-Risk Customers ke Reviews Analyze karna
print("\n🧠 Connecting to Gemini AI for Root-Cause & Retention Offer Generation...")
client = genai.Client(api_key=GEMINI_API_KEY)

# Top 15 High-Value At-Risk customers chunna (taaki free API limit mein fast chale)
high_risk_df = (
    df[(df["customer_segment"] == "High-Value At Risk")]
    .sort_values(by="total_spend", ascending=False)
    .head(15)
    .copy()
)

ai_results = []

for idx, row in high_risk_df.iterrows():
    prompt = f"""
    You are an AI Customer Retention Analyst for an Indian E-Commerce company.
    Analyze this high-value at-risk customer:
    - Customer ID: {row['customer_id']}
    - City/State: {row['city']}, {row['state']}
    - Total Spend: ₹{row['total_spend']}
    - Failed/Cancelled Orders: {row['failed_orders']} out of {row['total_orders']}
    - Customer Reviews: "{row['all_reviews']}"

    Respond ONLY in valid JSON format with exactly 3 keys:
    1. "root_cause": Short 2-3 word reason (e.g., "Late Delivery", "Product Quality", "Auto Cancellation", "Refund Delay", "Satisfied / Price").
    2. "recommended_offer": Specific Indian INR discount or coupon (e.g., "₹300 Flat Cashback + Priority Express Delivery").
    3. "retention_email": A short, polite 2-sentence personalized retention message for the customer.
    """
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )
        raw_text = (
            response.text.strip().replace("```json", "").replace("```", "").strip()
        )
        parsed = json.loads(raw_text)
        ai_results.append(
            {
                "customer_id": row["customer_id"],
                "ai_root_cause": parsed.get("root_cause", "General Dissatisfaction"),
                "ai_recommended_offer": parsed.get(
                    "recommended_offer", "₹250 Retention Voucher"
                ),
                "ai_retention_email": parsed.get(
                    "retention_email",
                    "We value your business! Enjoy ₹250 off your next order.",
                ),
            }
        )
        print(
            f"✨ AI Analyzed {row['customer_id']} -> Cause: {parsed.get('root_cause')}"
        )
        time.sleep(1)  # Rate limit safety
    except Exception as e:
        print(f"⚠️ Fallback for {row['customer_id']}: {e}")
        ai_results.append(
            {
                "customer_id": row["customer_id"],
                "ai_root_cause": "Delivery / Order Issue",
                "ai_recommended_offer": "₹300 Instant Coupon",
                "ai_retention_email": "We apologize for your recent experience. Use code STAY300 for ₹300 off!",
            }
        )

ai_df = pd.DataFrame(ai_results)

# Final Master Table banana (Power BI aur Streamlit App ke liye)
final_df = df.merge(ai_df, on="customer_id", how="left")
final_df["ai_root_cause"] = final_df["ai_root_cause"].fillna(
    "Not Analyzed (Low/Mid Priority)"
)
final_df["ai_recommended_offer"] = final_df["ai_recommended_offer"].fillna(
    "Standard 10% Loyalty Coupon"
)
final_df["ai_retention_email"] = final_df["ai_retention_email"].fillna(
    "Thank you for shopping with us!"
)

final_df.to_sql("final_churn_ai_master", conn, if_exists="replace", index=False)
final_df.to_csv("data/processed/final_churn_ai_master.csv", index=False)
conn.close()

print("\n🎉 BOOM! ML + GenAI Pipeline Complete!")
print("📁 Master Dataset saved at: 'data/processed/final_churn_ai_master.csv'")
