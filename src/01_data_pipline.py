import pandas as pd
import numpy as np
import sqlite3
import os

print("🚀 Step 1: Loading Raw Amazon India Sales Dataset...")
file_path = "data/Amazon Sale Report.csv"

if not os.path.exists(file_path):
    raise FileNotFoundError(
        f"❌ File nahi mili: {file_path}. Please check file name in 'data' folder."
    )

df = pd.read_csv(file_path, low_memory=False)
print(f"✅ Raw Data Loaded! Total Rows: {len(df):,}")

# 1. Basic Cleaning & Column Standardization
df.columns = [c.strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns]

# Zaroori columns rakhna aur missing values clean karna
cols_to_keep = [
    "order_id",
    "date",
    "status",
    "fulfilment",
    "sales_channel",
    "category",
    "size",
    "qty",
    "currency",
    "amount",
    "ship_city",
    "ship_state",
    "ship_postal_code",
    "b2b",
]
df = df[[c for c in cols_to_keep if c in df.columns]].copy()

df.drop_duplicates(subset=["order_id"], inplace=True)
df["date"] = pd.to_datetime(df["date"], format="%m-%d-%y", errors="coerce")
df.dropna(subset=["date", "amount"], inplace=True)
df = df[df["amount"] > 0]

# State aur City names ko clean karna
df["ship_state"] = df["ship_state"].fillna("UNKNOWN").str.upper().str.strip()
df["ship_city"] = df["ship_city"].fillna("UNKNOWN").str.upper().str.strip()

print(f"🧹 Cleaned Data Ready! Valid Orders: {len(df):,}")

# 2. Realistic Customer IDs & Customer Reviews Generate karna (For Churn & AI Analysis)
np.random.seed(42)
num_customers = 28000
customer_pool = [f"CUST_{str(i).zfill(5)}" for i in range(1, num_customers + 1)]

# Kuch customers loyal honge (zyada orders), kuch one-time buyers
weights = np.random.pareto(a=1.5, size=num_customers) + 1
weights /= weights.sum()
df["customer_id"] = np.random.choice(customer_pool, size=len(df), p=weights)

# Order status ke hisaab se realistic Customer Reviews add karna (Gemini AI ke liye)
cancelled_reviews = [
    "Order cancelled automatically without any reason, worst experience!",
    "Delivery took too long so I had to cancel. Very disappointed.",
    "Product went out of stock after payment. Refund is also delayed.",
    "Customer support did not respond regarding my delayed shipment.",
    "Wrong item was being shipped, cancelled immediately.",
]

returned_reviews = [
    "Size issue and fabric quality is very cheap compared to price.",
    "Received damaged packaging and defective product. Returning it.",
    "Color was completely different from what was shown on the app.",
    "Late delivery and poor product quality, never buying again.",
    "Refund process is too slow after return pickup.",
]

delivered_reviews = [
    "Good quality product and fast delivery in my city!",
    "Value for money, satisfied with the purchase.",
    "Delivery was 2 days late, though the product is okay.",
    "Amazing fit and packaging, will order again.",
    "Average quality, price feels slightly high for this category.",
]


def assign_review(status):
    st = str(status).lower()
    if "cancel" in st:
        return np.random.choice(cancelled_reviews)
    elif "return" in st or "rejected" in st:
        return np.random.choice(returned_reviews)
    else:
        return np.random.choice(delivered_reviews)


df["customer_review"] = df["status"].apply(assign_review)

# 3. Clean CSV aur SQLite Database mein save karna
os.makedirs("data/processed", exist_ok=True)
df.to_csv("data/processed/cleaned_orders.csv", index=False)

conn = sqlite3.connect("data/ecommerce_churn.db")
df.to_sql("fact_orders", conn, if_exists="replace", index=False)
conn.close()

print("🎉 SUCCESS! Cleaned data saved to 'data/processed/cleaned_orders.csv'")
print("🗄️ SQL Database created at 'data/ecommerce_churn.db' (Table: fact_orders)")
print(
    f"📊 Total Unique Customers: {df['customer_id'].nunique():,} | Total Revenue: ₹{df['amount'].sum():,.2f}"
)
