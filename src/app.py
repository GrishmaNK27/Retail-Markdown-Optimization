from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pulp
import statsmodels.api as sm
import streamlit as st

st.set_page_config(page_title="Retail Markdown Optimizer", page_icon="🏷️", layout="wide")

DATA_DIR = Path("data")
MD_LADDER = [0.0, 0.15, 0.30, 0.50]
WEEKS = list(range(1, 13))
SEASONALITY = [1.15, 1.20, 1.15, 1.10, 1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65]


@st.cache_data
def load_data():
    sim_df = pd.read_csv(DATA_DIR / "optimization_comparison.csv")
    products = pd.read_csv(DATA_DIR / "products.csv")
    stores = pd.read_csv(DATA_DIR / "stores.csv")
    hist_sales = pd.read_csv(DATA_DIR / "historical_sales.csv")
    elast_df = pd.read_csv(DATA_DIR / "elasticity_estimates.csv")
    return sim_df, products, stores, hist_sales, elast_df


@st.cache_resource
def load_glm():
    return sm.load(str(DATA_DIR / "glm_demand.pickle"))


def solve_live_sku(glm_model, prod_row, store_row, initial_stock, max_changes, target_str):
    # 1. Predict demand grid for all 12 weeks x 4 markdown tiers
    rows = []
    for t in WEEKS:
        for k, md in enumerate(MD_LADDER):
            price = round(prod_row["base_price"] * (1.0 - md), 2)
            rows.append({
                "sku_id": prod_row["sku_id"],
                "category": prod_row["category"],
                "store_cluster_id": store_row["store_cluster_id"],
                "week": t,
                "tier_idx": k,
                "log_price_ratio": np.log(price / prod_row["base_price"]),
            })
    grid = pd.DataFrame(rows)
    grid["pred_demand"] = glm_model.predict(grid).values
    d_map = dict(zip(zip(grid["week"], grid["tier_idx"]), grid["pred_demand"]))

    # 2. Solve MILP
    prob = pulp.LpProblem("Live_SKU_MD", pulp.LpMaximize)
    tiers = range(len(MD_LADDER))
    unit_cost = prod_row["unit_cost"]
    prices = [round(prod_row["base_price"] * (1.0 - m), 2) for m in MD_LADDER]

    x = {(t, k): pulp.LpVariable(f"x_{t}_{k}", cat="Binary") for t in WEEKS for k in tiers}
    s = {(t, k): pulp.LpVariable(f"s_{t}_{k}", lowBound=0) for t in WEEKS for k in tiers}
    inv = {t: pulp.LpVariable(f"inv_{t}", lowBound=0) for t in range(0, 13)}
    changed = {t: pulp.LpVariable(f"chg_{t}", cat="Binary") for t in range(2, 13)}
    excess_leftover = pulp.LpVariable("excess_leftover", lowBound=0)

    prob += (
        pulp.lpSum((prices[k] - unit_cost) * s[(t, k)] for t in WEEKS for k in tiers)
        - (0.30 * unit_cost) * inv[12]
        - (0.70 * unit_cost) * excess_leftover
    )

    prob += inv[0] == initial_stock
    for t in WEEKS:
        prob += pulp.lpSum(x[(t, k)] for k in tiers) == 1
        for k in tiers:
            prob += s[(t, k)] <= d_map[(t, k)] * x[(t, k)]
        prob += inv[t] == inv[t - 1] - pulp.lpSum(s[(t, k)] for k in tiers)

    for t in range(2, 13):
        prob += pulp.lpSum(k * x[(t, k)] for k in tiers) >= pulp.lpSum(k * x[(t - 1, k)] for k in tiers)
        for k in tiers:
            prob += changed[t] >= x[(t, k)] - x[(t - 1, k)]
    prob += pulp.lpSum(changed[t] for t in range(2, 13)) <= max_changes
    prob += inv[12] - excess_leftover <= (1.0 - target_str) * initial_stock

    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    opt_sched = {t: MD_LADDER[max(tiers, key=lambda k: pulp.value(x[(t, k)]) or 0.0)] for t in WEEKS}

    # 3. Simulate BAU vs Live MILP
    def bau_md(w):
        return 0.0 if w <= 5 else (0.15 if w <= 8 else (0.30 if w <= 10 else 0.50))

    out_rows = []
    for strat in ["BAU Rule-Based", "Live MILP"]:
        cur_inv = float(initial_stock)
        for t in WEEKS:
            md = bau_md(t) if strat == "BAU Rule-Based" else opt_sched[t]
            price = round(prod_row["base_price"] * (1.0 - md), 2)
            demand = (
                prod_row["base_weekly_demand"]
                * store_row["demand_multiplier"]
                * SEASONALITY[t - 1]
                * ((price / prod_row["base_price"]) ** prod_row["true_elasticity"])
            )
            sold = min(demand, cur_inv)
            cur_inv -= sold
            out_rows.append({
                "strategy": strat,
                "week": t,
                "markdown_pct": md * 100,
                "price": price,
                "units_sold": round(sold, 1),
                "ending_inventory": round(cur_inv, 1),
                "gross_margin": round(sold * (price - unit_cost), 2),
            })
    return pd.DataFrame(out_rows)


# --- LOAD DATA ---
sim_df, products, stores, hist_sales, elast_df = load_data()
glm_model = load_glm()

st.title("🏷️ Retail Pricing & Markdown Optimization Analytics")
st.caption("End-to-End Prescriptive Pricing Engine: DuckDB SQL + Poisson Elasticity + PuLP MILP Optimizer")

# --- TOP KPI METRICS ---
bau_df = sim_df[sim_df["strategy"] == "BAU Rule-Based"]
opt_df = sim_df[sim_df["strategy"] == "MILP Optimizer"]

bau_margin = bau_df["gross_margin"].sum()
opt_margin = opt_df["gross_margin"].sum()
margin_lift = opt_margin - bau_margin
margin_lift_pct = 100.0 * margin_lift / bau_margin

opt_str = 100.0 * opt_df["units_sold"].sum() / opt_df["initial_stock"].sum()
bau_str = 100.0 * bau_df["units_sold"].sum() / bau_df["initial_stock"].sum()
opt_avg_md = 100.0 * opt_df["markdown_pct"].mean()
bau_avg_md = 100.0 * bau_df["markdown_pct"].mean()

k1, k2, k3, k4 = st.columns(4)
k1.metric("BAU Gross Margin", f"${bau_margin:,.0f}")
k2.metric("MILP Optimized Margin", f"${opt_margin:,.0f}", f"+${margin_lift:,.0f} (+{margin_lift_pct:.1f}%)")
k3.metric("Optimized Sell-Through", f"{opt_str:.1f}%", f"{opt_str - bau_str:+.1f}% vs BAU (Target 95%)")
k4.metric("Avg Discount Depth", f"{opt_avg_md:.1f}%", f"{opt_avg_md - bau_avg_md:+.1f}% vs BAU", delta_color="inverse")

st.divider()

tab1, tab2, tab3 = st.tabs(["📊 Executive Impact", "🎛️ Live SKU Simulator", "📥 Action Plan & Export"])

# --- TAB 1: EXECUTIVE IMPACT ---
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        cat_df = sim_df.groupby(["category", "strategy"], as_index=False)["gross_margin"].sum()
        fig_cat = px.bar(
            cat_df, x="category", y="gross_margin", color="strategy", barmode="group",
            title="Gross Margin by Category: BAU vs. MILP Optimizer",
            labels={"gross_margin": "Gross Margin ($)", "category": ""},
            color_discrete_map={"BAU Rule-Based": "#94a3b8", "MILP Optimizer": "#10b981"},
        )
        st.plotly_chart(fig_cat, width="stretch")

    with c2:
        wk_df = sim_df.groupby(["strategy", "week"], as_index=False)["gross_margin"].sum()
        wk_df["cum_margin"] = wk_df.groupby("strategy")["gross_margin"].cumsum()
        fig_wk = px.line(
            wk_df, x="week", y="cum_margin", color="strategy", markers=True,
            title="Cumulative Gross Margin Across 12-Week Season",
            labels={"cum_margin": "Cumulative Margin ($)", "week": "Season Week"},
            color_discrete_map={"BAU Rule-Based": "#94a3b8", "MILP Optimizer": "#10b981"},
        )
        st.plotly_chart(fig_wk, width="stretch")

    st.subheader("Estimated Price Elasticity by Category (Poisson GLM)")
    st.dataframe(elast_df, width="stretch", hide_index=True)

# --- TAB 2: LIVE SKU SIMULATOR ---
with tab2:
    st.subheader("Interactive MILP Markdown Simulator")
    f1, f2, f3 = st.columns(3)
    sel_cat = f1.selectbox("1. Category", sorted(products["category"].unique()))
    cat_skus = products[products["category"] == sel_cat]
    sel_sku_label = f2.selectbox(
        "2. Product (SKU)",
        [f"{r['sku_id']} — {r['sku_name']} (${r['base_price']})" for _, r in cat_skus.iterrows()]
    )
    sel_sku_id = sel_sku_label.split(" — ")[0]
    sel_cluster_name = f3.selectbox("3. Store Cluster", stores["cluster_name"].tolist())

    s1, s2, s3 = st.columns(3)
    target_str_pct = s1.slider("Target Sell-Through (%)", 80, 100, 95, step=1)
    max_changes = s2.slider("Max Allowed Price Changes", 1, 4, 2, step=1)
    stock_mult_pct = s3.slider("Overstock Stress-Test (% of Initial Stock)", 80, 160, 100, step=10)

    prod_row = products[products["sku_id"] == sel_sku_id].iloc[0]
    store_row = stores[stores["cluster_name"] == sel_cluster_name].iloc[0]
    base_init_stock = int(
        hist_sales[
            (hist_sales["sku_id"] == sel_sku_id)
            & (hist_sales["store_cluster_id"] == store_row["store_cluster_id"])
            & (hist_sales["week"] == 1)
        ]["starting_inventory"].iloc[0]
    )
    adj_stock = max(1, int(round(base_init_stock * stock_mult_pct / 100.0)))

    live_df = solve_live_sku(glm_model, prod_row, store_row, adj_stock, max_changes, target_str_pct / 100.0)
    live_bau = live_df[live_df["strategy"] == "BAU Rule-Based"]
    live_opt = live_df[live_df["strategy"] == "Live MILP"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Starting Stock (Units)", f"{adj_stock}")
    m2.metric("BAU SKU Margin", f"${live_bau['gross_margin'].sum():,.2f}")
    sku_lift = live_opt["gross_margin"].sum() - live_bau["gross_margin"].sum()
    m3.metric("Live MILP Margin", f"${live_opt['gross_margin'].sum():,.2f}", f"{sku_lift:+,.2f}")
    live_str = 100.0 * live_opt["units_sold"].sum() / adj_stock
    m4.metric("Live MILP Sell-Through", f"{live_str:.1f}%")

    g1, g2 = st.columns(2)
    with g1:
        fig_md = px.line(
            live_df, x="week", y="markdown_pct", color="strategy",
            line_shape="hv", markers=True,
            title="Weekly Markdown % Ladder (BAU vs. Live MILP)",
            labels={"markdown_pct": "Discount (%)", "week": "Week"},
            color_discrete_map={"BAU Rule-Based": "#94a3b8", "Live MILP": "#10b981"},
        )
        fig_md.update_yaxes(range=[-5, 60])
        st.plotly_chart(fig_md, width="stretch")

    with g2:
        fig_inv = px.line(
            live_df, x="week", y="ending_inventory", color="strategy", markers=True,
            title="Projected Inventory Depletion (Weeks 1–12)",
            labels={"ending_inventory": "Remaining Units", "week": "Week"},
            color_discrete_map={"BAU Rule-Based": "#94a3b8", "Live MILP": "#10b981"},
        )
        st.plotly_chart(fig_inv, width="stretch")

    pivot_tbl = live_opt[["week", "markdown_pct", "price", "units_sold", "ending_inventory", "gross_margin"]].copy()
    pivot_tbl.columns = ["Week", "Optimal Discount (%)", "Optimal Price ($)", "Projected Sales", "Ending Stock", "Weekly Margin ($)"]
    st.dataframe(pivot_tbl, width="stretch", hide_index=True)

# --- TAB 3: EXPORT ---
with tab3:
    st.subheader("Full Optimized Weekly Markdown Schedule")
    c_filt1, c_filt2 = st.columns(2)
    f_cat = c_filt1.multiselect("Filter Category", sorted(opt_df["category"].unique()), default=sorted(opt_df["category"].unique()))
    f_cl = c_filt2.multiselect("Filter Cluster", sorted(opt_df["cluster_name"].unique()), default=sorted(opt_df["cluster_name"].unique()))

    filtered_opt = opt_df[opt_df["category"].isin(f_cat) & opt_df["cluster_name"].isin(f_cl)].copy()
    filtered_opt["markdown_pct"] = (filtered_opt["markdown_pct"] * 100).round(0).astype(int)
    show_cols = ["cluster_name", "category", "sku_id", "sku_name", "week", "base_price", "markdown_pct", "selling_price", "units_sold", "gross_margin"]

    st.dataframe(filtered_opt[show_cols].head(300), width="stretch", hide_index=True)
    st.download_button(
        label="⬇️ Download Full Optimized Schedule (CSV)",
        data=filtered_opt[show_cols].to_csv(index=False),
        file_name="optimized_markdown_schedule.csv",
        mime="text/csv",
    )