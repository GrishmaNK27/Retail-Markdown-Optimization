import duckdb
import pandas as pd
from pathlib import Path

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

DATA_DIR = Path("data")
SQL_DIR = Path("sql")
SQL_DIR.mkdir(exist_ok=True)

con = duckdb.connect(str(DATA_DIR / "retail.duckdb"), read_only=True)

q1_category_kpis = """
SELECT
    p.category,
    SUM(CASE WHEN h.week = 1 THEN h.starting_inventory ELSE 0 END) AS initial_units,
    SUM(h.units_sold) AS total_units_sold,
    SUM(CASE WHEN h.week = 12 THEN h.ending_inventory ELSE 0 END) AS leftover_units,
    ROUND(100.0 * SUM(h.units_sold) / NULLIF(SUM(CASE WHEN h.week = 1 THEN h.starting_inventory ELSE 0 END), 0), 1) AS sell_through_pct,
    ROUND(SUM(h.revenue), 2) AS total_revenue,
    ROUND(SUM(h.gross_margin), 2) AS total_margin,
    ROUND(100.0 * SUM(h.gross_margin) / NULLIF(SUM(h.revenue), 0), 1) AS margin_pct
FROM historical_sales h
JOIN products p ON h.sku_id = p.sku_id
GROUP BY p.category
ORDER BY total_margin DESC;
"""

q2_markdown_impact = """
SELECT
    p.category,
    ROUND(h.markdown_pct * 100, 0) AS markdown_pct,
    COUNT(*) AS active_sku_weeks,
    ROUND(AVG(h.units_sold), 2) AS avg_weekly_units,
    ROUND(AVG(h.selling_price), 2) AS avg_price,
    ROUND(AVG(h.gross_margin), 2) AS avg_weekly_margin
FROM historical_sales h
JOIN products p ON h.sku_id = p.sku_id
WHERE h.starting_inventory > 0
GROUP BY p.category, h.markdown_pct
ORDER BY p.category, h.markdown_pct;
"""

q3_cluster_kpis = """
SELECT
    s.cluster_name,
    SUM(CASE WHEN h.week = 1 THEN h.starting_inventory ELSE 0 END) AS initial_units,
    SUM(h.units_sold) AS units_sold,
    SUM(CASE WHEN h.week = 12 THEN h.ending_inventory ELSE 0 END) AS leftover_units,
    ROUND(100.0 * SUM(h.units_sold) / NULLIF(SUM(CASE WHEN h.week = 1 THEN h.starting_inventory ELSE 0 END), 0), 1) AS sell_through_pct,
    ROUND(SUM(CASE WHEN h.week = 12 THEN h.ending_inventory * p.unit_cost ELSE 0 END), 2) AS leftover_cost_value,
    ROUND(SUM(h.gross_margin), 2) AS total_margin
FROM historical_sales h
JOIN stores s ON h.store_cluster_id = s.store_cluster_id
JOIN products p ON h.sku_id = p.sku_id
GROUP BY s.cluster_name
ORDER BY total_margin DESC;
"""

sql_text = (
    f"-- Query 1: Category KPIs\n{q1_category_kpis}\n"
    f"-- Query 2: Markdown Tier Impact\n{q2_markdown_impact}\n"
    f"-- Query 3: Store Cluster KPIs\n{q3_cluster_kpis}"
)
(SQL_DIR / "retail_kpis.sql").write_text(sql_text)

print("\n=== 1. CATEGORY PERFORMANCE & SELL-THROUGH ===")
print(con.execute(q1_category_kpis).df().to_string(index=False))

print("\n=== 2. MARKDOWN TIER EFFECTIVENESS (IN-STOCK WEEKS ONLY) ===")
print(con.execute(q2_markdown_impact).df().to_string(index=False))

print("\n=== 3. STORE CLUSTER PERFORMANCE & LEFTOVER COST ===")
print(con.execute(q3_cluster_kpis).df().to_string(index=False))

con.close()