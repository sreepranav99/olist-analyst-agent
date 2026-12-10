"""Compute and cross-check exact ground-truth answers from olist.duckdb."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "olist.duckdb"
OUT_PATH = Path(__file__).resolve().parent / "ground_truth_computed.json"


def compute_all(db_path: Path = DB_PATH) -> dict:
    conn = duckdb.connect(str(db_path), read_only=True)
    gt: dict = {}

    try:
        # Q01: Total orders & delivered %
        total_orders, delivered_orders = conn.execute(
            """
            SELECT
                COUNT(*) AS total_orders,
                SUM(CASE WHEN order_status = 'delivered' THEN 1 ELSE 0 END) AS delivered
            FROM orders
            """
        ).fetchone()
        gt["q01_order_status_delivered"] = {
            "total_orders": int(total_orders),
            "delivered_orders": int(delivered_orders),
            "delivered_pct": round(100.0 * delivered_orders / total_orders, 2),
        }

        # Q02: Earliest and latest purchase date
        min_dt, max_dt = conn.execute(
            """
            SELECT
                CAST(MIN(order_purchase_timestamp) AS DATE)::VARCHAR,
                CAST(MAX(order_purchase_timestamp) AS DATE)::VARCHAR
            FROM orders
            """
        ).fetchone()
        gt["q02_date_range"] = {"earliest_date": min_dt, "latest_date": max_dt}

        # Q03: Total payment value
        total_pay = conn.execute("SELECT SUM(payment_value) FROM order_payments").fetchone()[0]
        gt["q03_total_gmv_payments"] = {"total_payment_value": round(float(total_pay), 2)}

        # Q04: Top 3 English product categories by item price
        top_cats = conn.execute(
            """
            SELECT
                COALESCE(ct.product_category_name_english, p.product_category_name) AS category,
                ROUND(SUM(oi.price), 2) AS revenue
            FROM order_items oi
            JOIN products p ON oi.product_id = p.product_id
            LEFT JOIN category_translation ct
                ON p.product_category_name = ct.product_category_name
            GROUP BY 1
            ORDER BY 2 DESC
            LIMIT 5
            """
        ).df()
        gt["q04_top_categories_revenue"] = top_cats.to_dict(orient="records")

        # Q05: Top 3 states (>=1000 delivered orders) by late delivery %
        worst_states = conn.execute(
            """
            SELECT
                c.customer_state AS state,
                COUNT(*) AS orders,
                ROUND(100.0 * SUM(CASE WHEN o.order_delivered_customer_date > o.order_estimated_delivery_date THEN 1 ELSE 0 END) / COUNT(*), 2) AS late_pct
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            WHERE o.order_status = 'delivered'
              AND o.order_delivered_customer_date IS NOT NULL
              AND o.order_estimated_delivery_date IS NOT NULL
            GROUP BY 1
            HAVING COUNT(*) >= 1000
            ORDER BY 3 DESC
            LIMIT 5
            """
        ).df()
        gt["q05_worst_states_delay"] = worst_states.to_dict(orient="records")

        # Q06: Payment type share (credit_card vs boleto)
        pay_share = conn.execute(
            """
            WITH tot AS (SELECT SUM(payment_value) AS total FROM order_payments)
            SELECT
                payment_type,
                ROUND(SUM(payment_value), 2) AS total_value,
                ROUND(100.0 * SUM(payment_value) / (SELECT total FROM tot), 2) AS pct_share
            FROM order_payments
            GROUP BY 1
            ORDER BY 2 DESC
            """
        ).df()
        gt["q06_payment_type_share"] = pay_share.to_dict(orient="records")

        # Q07: Highest rated English category (>= 500 reviews)
        top_rated = conn.execute(
            """
            WITH order_cats AS (
                SELECT DISTINCT
                    oi.order_id,
                    COALESCE(ct.product_category_name_english, p.product_category_name) AS category
                FROM order_items oi
                JOIN products p ON oi.product_id = p.product_id
                LEFT JOIN category_translation ct
                    ON p.product_category_name = ct.product_category_name
            )
            SELECT
                oc.category,
                COUNT(*) AS review_count,
                ROUND(AVG(r.review_score), 3) AS avg_score
            FROM order_cats oc
            JOIN order_reviews r ON oc.order_id = r.order_id
            WHERE oc.category IS NOT NULL
            GROUP BY 1
            HAVING COUNT(*) >= 500
            ORDER BY 3 DESC
            LIMIT 5
            """
        ).df()
        gt["q07_highest_rated_category"] = top_rated.to_dict(orient="records")

        # Q08: Unique customers with > 3 orders (customer_unique_id trap)
        repeat_custs = conn.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT c.customer_unique_id
                FROM orders o
                JOIN customers c ON o.customer_id = c.customer_id
                GROUP BY c.customer_unique_id
                HAVING COUNT(DISTINCT o.order_id) > 3
            )
            """
        ).fetchone()[0]
        gt["q08_repeat_customers_unique"] = {"customers_gt_3_orders": int(repeat_custs)}

        # Q09: order_items (price + freight) vs order_payments total
        items_price, items_freight, items_total = conn.execute(
            """
            SELECT
                ROUND(SUM(price), 2),
                ROUND(SUM(freight_value), 2),
                ROUND(SUM(price + freight_value), 2)
            FROM order_items
            """
        ).fetchone()
        gt["q09_items_vs_payments_total"] = {
            "items_price": float(items_price),
            "items_freight": float(items_freight),
            "items_price_plus_freight": float(items_total),
            "payments_total": round(float(total_pay), 2),
            "difference": round(float(total_pay) - float(items_total), 2),
        }

        # Q10: % of delivered orders arriving strictly after estimated date
        deliv_total, deliv_late = conn.execute(
            """
            SELECT
                COUNT(*) AS total_delivered,
                SUM(CASE WHEN order_delivered_customer_date > order_estimated_delivery_date THEN 1 ELSE 0 END) AS late
            FROM orders
            WHERE order_status = 'delivered'
              AND order_delivered_customer_date IS NOT NULL
              AND order_estimated_delivery_date IS NOT NULL
            """
        ).fetchone()
        gt["q10_late_delivery_pct"] = {
            "delivered_with_dates": int(deliv_total),
            "late_orders": int(deliv_late),
            "late_pct": round(100.0 * deliv_late / deliv_total, 2),
        }

        # Q11: Top 3 customer cities by total payment revenue
        top_cities = conn.execute(
            """
            WITH pay_by_order AS (
                SELECT order_id, SUM(payment_value) AS order_pay
                FROM order_payments
                GROUP BY order_id
            )
            SELECT
                c.customer_city AS city,
                ROUND(SUM(p.order_pay), 2) AS revenue
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            JOIN pay_by_order p ON o.order_id = p.order_id
            GROUP BY 1
            ORDER BY 2 DESC
            LIMIT 5
            """
        ).df()
        gt["q11_top_cities_revenue"] = top_cities.to_dict(orient="records")

        # Q12: Pearson correlation between delay days and review_score
        corr_df = conn.execute(
            """
            WITH rev AS (
                SELECT order_id, AVG(review_score) AS review_score
                FROM order_reviews
                GROUP BY order_id
            )
            SELECT
                DATE_DIFF('second', o.order_estimated_delivery_date, o.order_delivered_customer_date) / 86400.0 AS delay_days,
                r.review_score
            FROM orders o
            JOIN rev r ON o.order_id = r.order_id
            WHERE o.order_status = 'delivered'
              AND o.order_delivered_customer_date IS NOT NULL
              AND o.order_estimated_delivery_date IS NOT NULL
            """
        ).df()
        r_delay, p_delay = stats.pearsonr(corr_df["delay_days"], corr_df["review_score"])
        gt["q12_delay_review_corr"] = {
            "n_orders": int(len(corr_df)),
            "pearson_r": round(float(r_delay), 4),
            "p_value": float(p_delay),
        }

        # Q13: Credit card installments vs payment_value correlation (row-level)
        inst_df = conn.execute(
            """
            SELECT
                payment_installments,
                payment_value
            FROM order_payments
            WHERE payment_type = 'credit_card'
              AND payment_installments > 0
            """
        ).df()
        r_inst, p_inst = stats.pearsonr(inst_df["payment_installments"], inst_df["payment_value"])
        gt["q13_installments_aov_corr"] = {
            "n_rows": int(len(inst_df)),
            "pearson_r": round(float(r_inst), 4),
            "p_value": float(p_inst),
        }

        # Q14: Freight-to-price ratio SP vs BA + t-test
        freight_df = conn.execute(
            """
            SELECT
                c.customer_state AS state,
                oi.freight_value / oi.price AS freight_ratio
            FROM order_items oi
            JOIN orders o ON oi.order_id = o.order_id
            JOIN customers c ON o.customer_id = c.customer_id
            WHERE c.customer_state IN ('SP', 'BA')
              AND oi.price > 0
            """
        ).df()
        sp_vals = freight_df.loc[freight_df["state"] == "SP", "freight_ratio"]
        ba_vals = freight_df.loc[freight_df["state"] == "BA", "freight_ratio"]
        t_stat, p_val = stats.ttest_ind(sp_vals, ba_vals, equal_var=False)
        gt["q14_sp_vs_ba_freight_ttest"] = {
            "sp_mean_ratio": round(float(sp_vals.mean()), 4),
            "ba_mean_ratio": round(float(ba_vals.mean()), 4),
            "sp_n": int(len(sp_vals)),
            "ba_n": int(len(ba_vals)),
            "t_stat": round(float(t_stat), 4),
            "p_value": float(p_val),
        }

        # Q15: Outlier sellers (>=50 delivered orders) by late-delivery rate
        seller_df = conn.execute(
            """
            WITH seller_orders AS (
                SELECT DISTINCT
                    oi.seller_id,
                    o.order_id,
                    CASE WHEN o.order_delivered_customer_date > o.order_estimated_delivery_date THEN 1 ELSE 0 END AS is_late
                FROM order_items oi
                JOIN orders o ON oi.order_id = o.order_id
                WHERE o.order_status = 'delivered'
                  AND o.order_delivered_customer_date IS NOT NULL
                  AND o.order_estimated_delivery_date IS NOT NULL
            )
            SELECT
                seller_id,
                COUNT(*) AS order_count,
                ROUND(100.0 * SUM(is_late) / COUNT(*), 2) AS late_pct
            FROM seller_orders
            GROUP BY seller_id
            HAVING COUNT(*) >= 50
            ORDER BY late_pct DESC
            LIMIT 10
            """
        ).df()
        gt["q15_outlier_sellers"] = seller_df.to_dict(orient="records")

        # Q16: Monthly trend 2017-2018 peak
        monthly_df = conn.execute(
            """
            WITH pay AS (
                SELECT order_id, SUM(payment_value) AS rev
                FROM order_payments
                GROUP BY order_id
            )
            SELECT
                STRFTIME(o.order_purchase_timestamp, '%Y-%m') AS month,
                COUNT(*) AS order_volume,
                ROUND(SUM(COALESCE(p.rev, 0)), 2) AS total_revenue
            FROM orders o
            LEFT JOIN pay p ON o.order_id = p.order_id
            WHERE o.order_purchase_timestamp >= TIMESTAMP '2017-01-01'
              AND o.order_purchase_timestamp < TIMESTAMP '2019-01-01'
            GROUP BY 1
            ORDER BY 2 DESC
            LIMIT 3
            """
        ).df()
        gt["q16_chart_monthly_trend"] = monthly_df.to_dict(orient="records")

        # Q17: Review score by delivery timing buckets
        buckets_df = conn.execute(
            """
            WITH rev AS (
                SELECT order_id, AVG(review_score) AS review_score
                FROM order_reviews
                GROUP BY order_id
            ),
            base AS (
                SELECT
                    DATE_DIFF('second', o.order_estimated_delivery_date, o.order_delivered_customer_date) / 86400.0 AS delay_days,
                    r.review_score
                FROM orders o
                JOIN rev r ON o.order_id = r.order_id
                WHERE o.order_status = 'delivered'
                  AND o.order_delivered_customer_date IS NOT NULL
                  AND o.order_estimated_delivery_date IS NOT NULL
            )
            SELECT
                CASE
                    WHEN delay_days <= 0 THEN 'On-time or Early'
                    WHEN delay_days <= 3 THEN '1-3 Days Late'
                    WHEN delay_days <= 7 THEN '4-7 Days Late'
                    ELSE '>7 Days Late'
                END AS bucket,
                COUNT(*) AS orders,
                ROUND(AVG(review_score), 2) AS avg_review,
                ROUND(100.0 * SUM(CASE WHEN review_score <= 1.0 THEN 1 ELSE 0 END) / COUNT(*), 2) AS one_star_pct
            FROM base
            GROUP BY 1
            ORDER BY avg_review DESC
            """
        ).df()
        gt["q17_chart_delay_vs_review"] = buckets_df.to_dict(orient="records")

        # Q19 & Q20 Fact Sheet extras: lowest-rated categories (>= 500 reviews)
        lowest_rated = conn.execute(
            """
            WITH order_cats AS (
                SELECT DISTINCT
                    oi.order_id,
                    COALESCE(ct.product_category_name_english, p.product_category_name) AS category
                FROM order_items oi
                JOIN products p ON oi.product_id = p.product_id
                LEFT JOIN category_translation ct
                    ON p.product_category_name = ct.product_category_name
            )
            SELECT
                oc.category,
                COUNT(*) AS review_count,
                ROUND(AVG(r.review_score), 3) AS avg_score
            FROM order_cats oc
            JOIN order_reviews r ON oc.order_id = r.order_id
            WHERE oc.category IS NOT NULL
            GROUP BY 1
            HAVING COUNT(*) >= 500
            ORDER BY 3 ASC
            LIMIT 5
            """
        ).df()
        gt["q20_lowest_rated_categories"] = lowest_rated.to_dict(orient="records")

    finally:
        conn.close()

    OUT_PATH.write_text(json.dumps(gt, indent=2), encoding="utf-8")
    print(json.dumps(gt, indent=2))
    print(f"\nSaved ground truth to {OUT_PATH}")
    return gt


if __name__ == "__main__":
    compute_all()
