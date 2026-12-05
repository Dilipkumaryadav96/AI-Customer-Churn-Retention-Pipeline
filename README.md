# 🚀 AI-Powered Customer Churn & Revenue Retention Intelligence Pipeline

An end-to-end Data Analytics & Generative AI system built to detect customer churn, diagnose root causes from unstructured customer reviews, and automate personalized retention campaigns for Indian E-Commerce businesses.

## 🎯 Business Problem & Impact
- **Dataset:** 1,28,975+ real Indian e-commerce orders cleaned down to **63,180 valid transactions** across **20,752 unique customers** generating **₹4.20 Crore** in revenue.
- **Revenue at Risk Identified:** **₹64.88 Lakhs** across high-risk and dormant customer segments.
- **Actionable ROI:** Simulates retention offers projected to save **₹12.9+ Lakhs annually** at a 20% recovery rate.

## 🏗️ End-to-End Architecture
1. **Data Ingestion & Cleaning (`src/01_data_pipeline.py`):** Python ETL pipeline standardizing messy order logs, Indian states/cities, and customer feedback into a structured SQLite database (`data/ecommerce_churn.db`).
2. **SQL RFM & Segmentation (`sql/rfm_churn_analysis.sql` & `src/02_sql_rfm_modeling.py`):** Engineered Recency, Frequency, Monetary (RFM) metrics and cancellation rates to classify customers into *VIP Loyal*, *High-Value At Risk*, *Active Regular*, and *Churned*.
3. **Predictive ML & GenAI Engine (`src/03_ml_and_genai_engine.py`):** Trained an **XGBoost Classifier** for Churn Risk Scoring (0–100%) and integrated **Gemini AI** for review root-cause extraction.
4. **Interactive Decision App (`src/APP.PY`):**
   - **Hybrid Text-to-SQL AI Advisor:** Converts natural language (English/Hinglish/Hindi) into live SQLite queries with an editable SQL code inspector.
   - **Automated Churn Trigger Engine:** Automatically detects slipping/inactive customers and dispatches situation-aware retention emails.

## 🛠️ Tech Stack
- **Languages & Querying:** Python, SQL (SQLite, CTEs, Window Logic)
- **Data & ML:** Pandas, NumPy, Scikit-Learn, XGBoost
- **Generative AI:** Google Gemini API (`google-genai`), Text-to-SQL Routing
- **Visualization & Deployment:** Streamlit, Plotly, GitHub

## 🔐 Local Setup
1. Install dependencies with `pip install -r requirements.txt`.
2. Create `.streamlit/secrets.toml` locally with `GEMINI_API_KEY="your-key"`; never commit this file.
3. Keep input data and generated files under `data/` locally. This folder is ignored by Git because it may contain customer information.
4. Start the dashboard with `python -m streamlit run src/APP.py`.
-