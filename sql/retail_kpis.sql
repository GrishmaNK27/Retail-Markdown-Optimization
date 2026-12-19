-- Query 1: Category KPIs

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

-- Query 2: Markdown Tier Impact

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

-- Query 3: Store Cluster KPIs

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
