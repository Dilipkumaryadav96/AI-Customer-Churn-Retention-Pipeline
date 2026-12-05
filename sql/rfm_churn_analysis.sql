-- Customer-level RFM & Churn Feature Engineering Query
WITH max_date_cte AS (
    SELECT
        MAX(date) AS dataset_max_date
    FROM
        fact_orders
),
customer_summary AS (
    SELECT
        customer_id,
        MAX(ship_city) AS city,
        MAX(ship_state) AS state,
        COUNT(order_id) AS total_orders,
        SUM(
            CASE
                WHEN LOWER(status) LIKE '%cancel%'
                OR LOWER(status) LIKE '%return%' THEN 1
                ELSE 0
            END
        ) AS failed_orders,
        ROUND(SUM(amount), 2) AS total_spend,
        ROUND(AVG(amount), 2) AS avg_order_value,
        CAST(
            julianday(
                (
                    SELECT
                        dataset_max_date
                    FROM
                        max_date_cte
                )
            ) - julianday(MAX(date)) AS INTEGER
        ) AS recency_days,
        GROUP_CONCAT(customer_review, ' | ') AS all_reviews
    FROM
        fact_orders
    GROUP BY
        customer_id
)
SELECT
    *,
    ROUND((failed_orders * 100.0) / total_orders, 1) AS failure_rate_pct,
    CASE
        WHEN recency_days > 45
        OR (failed_orders * 1.0 / total_orders) >= 0.5 THEN 1
        ELSE 0
    END AS is_churned,
    CASE
        WHEN total_spend >= 3000
        AND recency_days <= 30 THEN 'VIP Loyal'
        WHEN total_spend >= 3000
        AND recency_days > 30 THEN 'High-Value At Risk'
        WHEN total_spend < 3000
        AND recency_days <= 30 THEN 'Active Regular'
        ELSE 'Churned / Lost'
    END AS customer_segment
FROM
    customer_summary;