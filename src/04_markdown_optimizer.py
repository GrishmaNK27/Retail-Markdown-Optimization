from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import pulp
import statsmodels.api as sm

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

DATA_DIR = Path("data")
MD_LADDER = [0.0, 0.15, 0.30, 0.50]
WEEKS = list(range(1, 13))
SEASONALITY = [1.15, 1.20, 1.15, 1.10, 1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65]

# 1. Load Data & Trained Poisson GLM Demand Model
con = duckdb.connect(str(DATA_DIR / "retail.duckdb"))
products = con.execute("SELECT * FROM products").df()
stores = con.execute("SELECT * FROM stores").df()
init_inv_df = con.execute("""
    SELECT store_cluster_id, sku_id, starting_inventory AS initial_stock
    FROM historical_sales
    WHERE week = 1
""").df()

glm_model = sm.load(str(DATA_DIR / "glm_demand.pickle"))

# 2. Vectorized Demand Forecast for All (SKU x Cluster x Week x Markdown Tier)
print("Scoring 11,520 SKU-Cluster-Week-Tier demand combinations...")
grid = init_inv_df.merge(products[["sku_id", "category", "base_price", "unit_cost"]], on="sku_id")
grid = grid.loc[grid.index.repeat(len(WEEKS))].reset_index(drop=True)
grid["week"] = np.tile(WEEKS, len(init_inv_df))
grid = grid.loc[grid.index.repeat(len(MD_LADDER))].reset_index(drop=True)
grid["tier_idx"] = np.tile(range(len(MD_LADDER)), len(init_inv_df) * len(WEEKS))
grid["markdown_pct"] = grid["tier_idx"].map(lambda k: MD_LADDER[k])
grid["selling_price"] = (grid["base_price"] * (1.0 - grid["markdown_pct"])).round(2)
grid["log_price_ratio"] = np.log(grid["selling_price"] / grid["base_price"])
grid["pred_demand"] = glm_model.predict(grid).values

# Fast lookup dictionary: demand_map[(cluster, sku, week, tier_idx)] -> pred_demand
demand_map = dict(
    zip(
        zip(grid["store_cluster_id"], grid["sku_id"], grid["week"], grid["tier_idx"]),
        grid["pred_demand"],
    )
)

# 3. Solve MILP Optimization for Each SKU-Cluster
def solve_sku_cluster_milp(cluster_id, sku_id, base_price, unit_cost, initial_stock,
                           max_changes=2, target_str=0.95):
    prob = pulp.LpProblem(f"MD_{cluster_id}_{sku_id}", pulp.LpMaximize)
    tiers = range(len(MD_LADDER))
    prices = [round(base_price * (1.0 - m), 2) for m in MD_LADDER]

    # Decision Variables
    x = {(t, k): pulp.LpVariable(f"x_{t}_{k}", cat="Binary") for t in WEEKS for k in tiers}
    s = {(t, k): pulp.LpVariable(f"s_{t}_{k}", lowBound=0) for t in WEEKS for k in tiers}
    inv = {t: pulp.LpVariable(f"inv_{t}", lowBound=0) for t in range(0, 13)}
    changed = {t: pulp.LpVariable(f"chg_{t}", cat="Binary") for t in range(2, 13)}
    excess_leftover = pulp.LpVariable("excess_leftover", lowBound=0)

    # Objective: Maximize Gross Margin - Leftover Write-off Penalties
    margin_term = pulp.lpSum(
        (prices[k] - unit_cost) * s[(t, k)] for t in WEEKS for k in tiers
    )
    penalty_term = (0.30 * unit_cost) * inv[12] + (0.70 * unit_cost) * excess_leftover
    prob += margin_term - penalty_term

    # Constraints
    prob += inv[0] == initial_stock

    for t in WEEKS:
        prob += pulp.lpSum(x[(t, k)] for k in tiers) == 1
        for k in tiers:
            d_hat = demand_map[(cluster_id, sku_id, t, k)]
            prob += s[(t, k)] <= d_hat * x[(t, k)]
        prob += inv[t] == inv[t - 1] - pulp.lpSum(s[(t, k)] for k in tiers)

    # Monotonicity (no price increases) & Max Price Changes
    for t in range(2, 13):
        prob += pulp.lpSum(k * x[(t, k)] for k in tiers) >= pulp.lpSum(k * x[(t - 1, k)] for k in tiers)
        for k in tiers:
            prob += changed[t] >= x[(t, k)] - x[(t - 1, k)]
    prob += pulp.lpSum(changed[t] for t in range(2, 13)) <= max_changes

    # Target Sell-Through Soft Constraint
    target_leftover = (1.0 - target_str) * initial_stock
    prob += inv[12] - excess_leftover <= target_leftover

    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    schedule = {}
    for t in WEEKS:
        chosen_k = max(tiers, key=lambda k: pulp.value(x[(t, k)]))
        schedule[t] = MD_LADDER[chosen_k]
    return schedule

print("Solving 240 MILP optimization models (max 2 price changes, 95% target sell-through)...")
meta_df = init_inv_df.merge(products, on="sku_id").merge(stores, on="store_cluster_id")

opt_schedules = {}
for idx, row in meta_df.iterrows():
    key = (row["store_cluster_id"], row["sku_id"])
    opt_schedules[key] = solve_sku_cluster_milp(
        row["store_cluster_id"], row["sku_id"],
        row["base_price"], row["unit_cost"], row["initial_stock"]
    )
    if (idx + 1) % 60 == 0:
        print(f"  Solved {idx + 1} / {len(meta_df)} SKU-Clusters...")

# 4. Evaluate BAU Rule-Based vs. AI MILP Optimizer on Ground-Truth Demand
def bau_schedule(week):
    if week <= 5: return 0.0
    if week <= 8: return 0.15
    if week <= 10: return 0.30
    return 0.50

sim_rows = []
for _, row in meta_df.iterrows():
    key = (row["store_cluster_id"], row["sku_id"])
    for strategy in ["BAU Rule-Based", "MILP Optimizer"]:
        inv = float(row["initial_stock"])
        for t in WEEKS:
            md = bau_schedule(t) if strategy == "BAU Rule-Based" else opt_schedules[key][t]
            price = round(row["base_price"] * (1.0 - md), 2)
            price_ratio = price / row["base_price"]
            true_demand = (
                row["base_weekly_demand"]
                * row["demand_multiplier"]
                * SEASONALITY[t - 1]
                * (price_ratio ** row["true_elasticity"])
            )
            sold = min(true_demand, inv)
            inv -= sold
            rev = sold * price
            margin = sold * (price - row["unit_cost"])

            sim_rows.append({
                "strategy": strategy,
                "store_cluster_id": row["store_cluster_id"],
                "cluster_name": row["cluster_name"],
                "sku_id": row["sku_id"],
                "sku_name": row["sku_name"],
                "category": row["category"],
                "week": t,
                "initial_stock": row["initial_stock"] if t == 1 else 0.0,
                "base_price": row["base_price"],
                "unit_cost": row["unit_cost"],
                "markdown_pct": md,
                "selling_price": price,
                "units_sold": sold,
                "ending_inventory": inv if t == 12 else 0.0,
                "revenue": rev,
                "gross_margin": margin,
            })

sim_df = pd.DataFrame(sim_rows)

# 5. Executive Summary Comparison
summary = sim_df.groupby("strategy").agg(
    initial_units=("initial_stock", "sum"),
    units_sold=("units_sold", "sum"),
    leftover_units=("ending_inventory", "sum"),
    total_revenue=("revenue", "sum"),
    total_margin=("gross_margin", "sum"),
    avg_markdown_pct=("markdown_pct", lambda s: 100.0 * s.mean())
).reset_index()

summary["sell_through_pct"] = (100.0 * summary["units_sold"] / summary["initial_units"]).round(1)
summary["margin_pct"] = (100.0 * summary["total_margin"] / summary["total_revenue"]).round(1)
for col in ["initial_units", "units_sold", "leftover_units", "total_revenue", "total_margin", "avg_markdown_pct"]:
    summary[col] = summary[col].round(2)

bau_m = summary.loc[summary["strategy"] == "BAU Rule-Based", "total_margin"].iloc[0]
opt_m = summary.loc[summary["strategy"] == "MILP Optimizer", "total_margin"].iloc[0]
lift_dollars = opt_m - bau_m
lift_pct = 100.0 * lift_dollars / bau_m

print("\n=== 1. EXECUTIVE SUMMARY: BAU RULE-BASED vs. MILP OPTIMIZER ===")
print(summary.to_string(index=False))
print(f"\n>>> NET GROSS MARGIN LIFT: +${lift_dollars:,.2f} (+{lift_pct:.2f}%) <<<")

# 6. Category-Level Margin Lift
cat_comp = sim_df.pivot_table(
    index="category", columns="strategy", values="gross_margin", aggfunc="sum"
).reset_index()
cat_comp["margin_lift_$"] = (cat_comp["MILP Optimizer"] - cat_comp["BAU Rule-Based"]).round(2)
cat_comp["margin_lift_%"] = (100.0 * cat_comp["margin_lift_$"] / cat_comp["BAU Rule-Based"]).round(2)
for col in ["BAU Rule-Based", "MILP Optimizer"]:
    cat_comp[col] = cat_comp[col].round(2)

print("\n=== 2. CATEGORY MARGIN LIFT BREAKDOWN ===")
print(cat_comp.to_string(index=False))

# 7. Save Results to CSV & DuckDB for Dashboard (Step 6)
opt_only = sim_df[sim_df["strategy"] == "MILP Optimizer"].copy()
opt_only.to_csv(DATA_DIR / "optimized_markdown_schedule.csv", index=False)
sim_df.to_csv(DATA_DIR / "optimization_comparison.csv", index=False)

con.execute("CREATE OR REPLACE TABLE optimization_comparison AS SELECT * FROM sim_df")
con.close()
print("\nSaved optimization results to data/ and DuckDB!")