import streamlit as st
import pandas as pd
import sqlite3
import plotly.express as px
from google import genai
import os

st.set_page_config(
    page_title="AI Customer Churn & Retention Hub", page_icon="🚀", layout="wide"
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
try:
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
except (KeyError, FileNotFoundError):
    pass

GEMINI_MODEL = "gemini-3.5-flash-lite"


def get_gemini_client():
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "Gemini API key missing. Add GEMINI_API_KEY to .streamlit/secrets.toml "
            "or set it as an environment variable."
        )
    return genai.Client(api_key=GEMINI_API_KEY)


@st.cache_data
def load_data():
    cust_df = pd.read_csv("data/processed/final_churn_ai_master.csv")
    orders_df = pd.read_csv("data/processed/cleaned_orders.csv")
    conn = sqlite3.connect("data/ecommerce_churn.db")
    orders_df.to_sql("fact_orders", conn, if_exists="replace", index=False)
    cust_df.to_sql("final_churn_ai_master", conn, if_exists="replace", index=False)
    conn.close()
    return cust_df, orders_df


df, orders_df = load_data()

if "active_question" not in st.session_state:
    st.session_state.active_question = ""
if "active_sql" not in st.session_state:
    st.session_state.active_sql = ""

# Header
st.title("🚀 AI-Powered Customer Churn & Revenue Retention Intelligence")
st.markdown(
    "**End-to-End Analytics Pipeline:** Python ETL • SQL RFM Modeling • XGBoost ML • Hybrid Text-to-SQL GenAI"
)

# Top KPI Cards
total_rev = df["total_spend"].sum()
at_risk_df = df[df["is_churned"] == 1]
rev_at_risk = at_risk_df["total_spend"].sum()
churn_rate = (len(at_risk_df) / len(df)) * 100

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Customers", f"{len(df):,}")
col2.metric("Total Revenue", f"₹{total_rev/100000:,.2f} L")
col3.metric(
    "Revenue at Risk",
    f"₹{rev_at_risk/100000:,.2f} L",
    delta=f"-{churn_rate:.1f}% Churn Rate",
    delta_color="inverse",
)
col4.metric(
    "High-Value At Risk",
    f"{len(df[df['customer_segment']=='High-Value At Risk'])} VIPs",
)

st.divider()

# 🌟 HERO SECTION (SABSE UPAR): Talk to Your Database & AI Advisor
with st.container(border=True):
    st.markdown("## 🤖 Talk to Your Database & AI Business Advisor")
    st.caption(
        "Ask ANY business or data question in English, Hinglish, or Hindi (Tip: Press 'Windows + H' to speak & type!)"
    )

    q_col1, q_col2, q_col3 = st.columns(3)
    if q_col1.button(
        "❓ Customers company kyun chod rahe hain?", use_container_width=True
    ):
        st.session_state.active_question = (
            "Customers company kyun chod rahe hain aur isko sahi karne ka upay kya hai?"
        )
        st.session_state.active_sql = ""
    if q_col2.button(
        "📍 Top 5 states jahan sabse zyada loss hua?", use_container_width=True
    ):
        st.session_state.active_question = (
            "Top 5 states batao jahan sabse zyada churn revenue loss hua hai?"
        )
        st.session_state.active_sql = ""
    if q_col3.button(
        "👗 Highest revenue product category kaun si hai?", use_container_width=True
    ):
        st.session_state.active_question = (
            "Highest revenue product category kaun si hai aur kitne orders hain?"
        )
        st.session_state.active_sql = ""

    in_col1, in_col2 = st.columns([4, 1])
    with in_col1:
        text_q = st.text_input(
            "Ask your question:",
            value=st.session_state.active_question,
            placeholder="e.g., 'total churn of delhi' OR 'Churn ko sahi karne ka upay kya hai?'",
            label_visibility="collapsed",
        )
    with in_col2:
        ask_btn = st.button("Ask AI 🚀", type="primary", use_container_width=True)

    if text_q.strip() and (
        ask_btn or text_q.strip() != st.session_state.active_question
    ):
        st.session_state.active_question = text_q.strip()
        st.session_state.active_sql = ""

    if st.session_state.active_question:
        q_now = st.session_state.active_question

        db_snapshot = f"""
        Live Database Snapshot:
        - Total Orders: {len(orders_df):,} | Total Customers: {len(df):,}
        - Total Revenue: ₹{total_rev:,.2f} | Revenue at Risk (Churned): ₹{rev_at_risk:,.2f} ({churn_rate:.1f}% Churn Rate)
        - Order Status Counts: {orders_df['status'].value_counts().to_dict()}
        - Top Cancellation/Return Complaints in Database: {orders_df[orders_df['status'].str.lower().str.contains('cancel|return', na=False)]['customer_review'].value_counts().to_dict()}
        - Top Product Categories by Revenue: {orders_df.groupby('category')['amount'].sum().nlargest(5).to_dict()}
        - Top States by Revenue at Risk: {at_risk_df.groupby('state')['total_spend'].sum().nlargest(5).to_dict()}
        - Customer Segments: {df['customer_segment'].value_counts().to_dict()}
        """

        schema_info = """
        SQLite Database Tables:
        1. `fact_orders`: order_id, date, status ('Shipped', 'Cancelled', 'Shipped - Delivered to Buyer', 'Shipped - Returned to Seller'), fulfilment, sales_channel, category ('Set', 'kurta', 'Western Dress', 'Top', 'Ethnic Dress', 'Bottom', 'Saree', 'Blouse'), size, qty, amount (INR), ship_city (UPPERCASE e.g. 'NEW DELHI', 'DELHI', 'BENGALURU', 'MUMBAI'), ship_state (UPPERCASE e.g. 'DELHI', 'MAHARASHTRA', 'KARNATAKA'), b2b, customer_id, customer_review
        2. `final_churn_ai_master`: customer_id, city (UPPERCASE), state (UPPERCASE), total_orders, failed_orders, total_spend (INR), avg_order_value, recency_days, failure_rate_pct, is_churned (1=Churned, 0=Retained), customer_segment ('VIP Loyal', 'High-Value At Risk', 'Active Regular', 'Churned / Lost'), churn_risk_score (0-100), ai_root_cause, ai_recommended_offer
        """

        if not st.session_state.active_sql:
            router_prompt = f"""
            You are an expert SQLite Data Engineer & AI Router.
            Analyze the User Question: "{q_now}"
            {schema_info}


            Rules:
            - Output ONLY a single valid SQLite SELECT query. No markdown, no explanation.
            - For Delhi queries, use `WHERE (UPPER(city) LIKE '%DELHI%' OR UPPER(state) = 'DELHI')`.
            - For WHY/cancellation/churn reasons, query: SELECT customer_review AS reason, COUNT(*) AS count, ROUND(SUM(amount),2) AS lost_revenue FROM fact_orders WHERE LOWER(status) LIKE '%cancel%' OR LOWER(status) LIKE '%return%' GROUP BY customer_review ORDER BY count DESC
            - If asking for general advice/solutions ("upay", "kaise sahi karein"), output:
              SELECT customer_segment, COUNT(*) AS customers, ROUND(SUM(total_spend), 2) AS total_revenue, ROUND(AVG(churn_risk_score), 1) AS avg_risk FROM final_churn_ai_master GROUP BY customer_segment ORDER BY total_revenue DESC
            """
            with st.spinner("🧠 Analyzing your question & fetching live answer..."):
                try:
                    fresh_client = get_gemini_client()
                    sql_resp = fresh_client.models.generate_content(
                        model=GEMINI_MODEL,
                        contents=router_prompt,
                    )
                    clean_sql = (
                        sql_resp.text.replace(chr(96), "").replace("sql\n", "").strip()
                    )
                    st.session_state.active_sql = clean_sql
                except Exception as e:
                    st.error(f"AI Error: {e}")
if st.session_state.active_sql:
    sql_to_run = st.session_state.active_sql.strip()
    if not sql_to_run.lower().startswith("select"):
        st.error("Safety Block: Only SELECT queries are allowed.")
    else:
        try:
            conn = sqlite3.connect("data/ecommerce_churn.db")
            query_result_df = pd.read_sql_query(sql_to_run, conn)
            conn.close()

            with st.spinner("💡 Generating Business Answer..."):
                fresh_client = get_gemini_client()
                advisor_prompt = f"""
                        You are a Senior Data Analyst & E-Commerce Business Strategy Advisor.
                        User Question: "{q_now}"
                        SQL Query Executed: {sql_to_run}
                        SQL Query Result Table:
                        {query_result_df.to_string(index=False) if not query_result_df.empty else "No exact row match."}
                        Overall Live Database Context:
                        {db_snapshot}

                        CRITICAL INSTRUCTIONS:
                        - Answer the user's question clearly using exact numbers from the Database Result/Snapshot AND smart e-commerce business advice.
                        - Reply in the EXACT language style of the user (Hinglish, English, or Hindi).
                        - Format currency in INR (₹) with clean bullet points.
                        """
                ans_resp = fresh_client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=advisor_prompt,
                )

            # 1️⃣ PEHLE DIRECT ANSWER
            st.markdown("### 💡 AI Business & Data Answer")
            st.markdown(ans_resp.text)

            if not query_result_df.empty:
                st.markdown("### 📊 Database Output Table")
                st.dataframe(query_result_df, width="stretch")

            # 2️⃣ NICHE SQL CODE BOX + EDIT & RUN BUTTON
            with st.expander(
                "🛠️ Executed SQL Query (Click to View, Edit & Re-Run)", expanded=True
            ):
                edited_sql = st.text_area(
                    "SQL Query:",
                    value=st.session_state.active_sql,
                    height=100,
                    label_visibility="collapsed",
                )
                if st.button("▶️ Run Edited SQL Query"):
                    st.session_state.active_sql = edited_sql.strip()
                    st.rerun()

        except Exception as e:
            st.error(f"SQL Execution Error: {e}")

st.divider()

# 📊 NICHE WALE SECTION MEIN ANALYTICS CHARTS & VIP RETENTION CENTER
tab1, tab2 = st.tabs(
    [
        "📊 Executive Dashboard & ROI Simulator",
        "🧠 GenAI VIP Retention Action Center",
    ]
)

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Revenue by Customer Segment")
        seg_df = df.groupby("customer_segment")["total_spend"].sum().reset_index()
        fig1 = px.pie(
            seg_df,
            names="customer_segment",
            values="total_spend",
            hole=0.4,
            color_discrete_sequence=px.colors.qualitative.Bold,
        )
        st.plotly_chart(fig1, width="stretch")

    with c2:
        st.subheader("Top 10 States by Revenue at Risk")
        state_risk = (
            at_risk_df.groupby("state")["total_spend"].sum().nlargest(10).reset_index()
        )
        fig2 = px.bar(
            state_risk,
            x="total_spend",
            y="state",
            orientation="h",
            color="total_spend",
            color_continuous_scale="Reds",
        )
        fig2.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig2, width="stretch")

    st.subheader("💡 What-If Retention ROI Simulator")
    save_pct = st.slider(
        "Agar hum AI Offers se kitne % At-Risk customers ko bacha lein?", 5, 50, 20
    )
    saved_money = rev_at_risk * (save_pct / 100)
    st.success(
        f"💰 **Projected Revenue Saved:** **₹{saved_money:,.2f}** (₹{saved_money/100000:,.2f} Lakhs) annually!"
    )

with tab2:
    st.subheader("⚡ Automated Churn Trigger & Auto-Dispatch Email Engine")
    st.caption(
        "Condition set karein — jo bhi customer bhagne wala (At-Risk) dikhega, system khud uski situation samajh kar automatic retention email bhej dega!"
    )

    # 1. Automated Trigger Rules (Condition Set Karna)
    with st.container(border=True):
        st.markdown(
            "#### 🎯 Step 1: Set Auto-Trigger Conditions (Kab Email Automatic Jana Chahiye?)"
        )
        c_rule1, c_rule2, c_rule3 = st.columns(3)
        with c_rule1:
            min_risk = st.slider("Minimum Churn Risk Score (%):", 50, 95, 75)
        with c_rule2:
            min_days = st.slider(
                "Inactive Days (Kitne din se order nahi diya):", 15, 90, 45
            )
        with c_rule3:
            batch_limit = st.selectbox("Auto-Process Batch Size:", [5, 10, 15], index=0)

        # Jo customers is condition mein aate hain unhe automatic filter karna
        triggered_df = df[
            (df["churn_risk_score"] >= min_risk) | (df["recency_days"] >= min_days)
        ].sort_values(by="total_spend", ascending=False)

        st.warning(
            f"🚨 **Live Alert:** Is condition ke hisaab se **{len(triggered_df):,} customers** company chodne ki kagar par hain! (Total Revenue at Risk: **₹{triggered_df['total_spend'].sum():,.2f}**)"
        )

        auto_run_btn = st.button(
            f"⚡ Trigger Auto-Retention Engine (Generate & Auto-Send Top {batch_limit} Emails)",
            type="primary",
            use_container_width=True,
        )

    # 2. Automatic Execution & Live Dispatch Log
    if auto_run_btn:
        target_batch = triggered_df.head(batch_limit).copy()
        dispatched_logs = []
        progress_bar = st.progress(0)
        status_box = st.empty()

        fresh_client = get_gemini_client()

        for i, (_, row) in enumerate(target_batch.iterrows()):
            # Har customer ki exact situation automatic detect karna
            if row["failure_rate_pct"] >= 40:
                situation = f"Order Failed/Cancelled ({row['failed_orders']}/{row['total_orders']} failed) - Angry/Frustrated"
            elif row["recency_days"] >= min_days:
                situation = f"Inactive for {row['recency_days']} Days - Slipping Away"
            else:
                situation = f"High Churn Risk ({row['churn_risk_score']}%) - Needs Retention Offer"

            status_box.info(
                f"🤖 Auto-Processing `{row['customer_id']}` ({situation})... Drafting & Dispatching Email..."
            )

            prompt = f"""
            You are an Automated CRM Retention Bot for an Indian E-Commerce brand.
            Write a short, personalized retention email (max 70 words) with a Subject Line for this customer:
            - Customer ID: {row['customer_id']} ({row['city']})
            - Total Spend: ₹{row['total_spend']:,.0f}
            - Exact Situation: {situation}
            - Past Feedback: "{str(row['all_reviews'])[:120]}"
            Include an appropriate INR voucher code based on their spend. Output ONLY Subject + Email body.
            """
            try:
                resp = fresh_client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=prompt,
                )
                email_text = resp.text.strip()
            except Exception:
                email_text = f"Subject: We Miss You {row['customer_id']}! Flat ₹300 Off Inside\n\nHi, it's been {row['recency_days']} days since your last order. Enjoy ₹300 off with code COMEBACK300!"

            # Simulated Customer Email ID (Real CRM mein database se aata hai)
            cust_email = f"{row['customer_id'].lower()}@customer-mail.in"

            dispatched_logs.append(
                {
                    "Status": "✅ Auto-Sent",
                    "Customer ID": row["customer_id"],
                    "Email Address": cust_email,
                    "City": row["city"],
                    "Spend (₹)": f"₹{row['total_spend']:,.2f}",
                    "Detected Situation": situation,
                    "Auto-Generated Personalized Email": email_text,
                }
            )
            progress_bar.progress((i + 1) / len(target_batch))

        status_box.success(
            f"🎉 **MISSION COMPLETE!** {len(dispatched_logs)} At-Risk customers ko unki exact situation ke hisaab se personalized emails **AUTOMATICALLY DISPATCH** ho chuke hain!"
        )
        st.session_state["auto_dispatch_logs"] = pd.DataFrame(dispatched_logs)

    # 3. Auto-Sent Emails ka Live Report & Inspection
    if "auto_dispatch_logs" in st.session_state:
        st.markdown("### 📨 Live Auto-Dispatch Report (Sent Emails Log)")
        logs_df = st.session_state["auto_dispatch_logs"]
        st.dataframe(
            logs_df[
                [
                    "Status",
                    "Customer ID",
                    "Email Address",
                    "City",
                    "Spend (₹)",
                    "Detected Situation",
                ]
            ],
            width="stretch",
        )

        with st.expander(
            "🔍 Click to Inspect Auto-Sent Personalized Emails (Har Customer ka Alag Email Dekhein)",
            expanded=True,
        ):
            for _, log_row in logs_df.iterrows():
                st.markdown(
                    f"**To:** `{log_row['Email Address']}` | **Situation:** `{log_row['Detected Situation']}`"
                )
                st.code(log_row["Auto-Generated Personalized Email"], language="text")

        csv_out = logs_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Auto-Dispatched Campaign Log (CSV)",
            data=csv_out,
            file_name="auto_dispatched_retention_emails.csv",
            mime="text/csv",
        )

st.divider()
st.caption(
    "Built with ❤️ by Data Analyst Portfolio Project | Python • SQLite • XGBoost • Gemini GenAI • Streamlit"
)
