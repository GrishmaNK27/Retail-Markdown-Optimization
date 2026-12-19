import pickle
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

DATA_DIR = Path("data")
con = duckdb.connect(str(DATA_DIR / "retail.duckdb"), read_only=True)

# 1. Load & Filter to Uncensored In-Stock Weeks
df = con.execute("""
    SELECT
        h.*,
        p.category,
        p.unit_cost,
        p.true_elasticity
    FROM historical_sales h
    JOIN products p ON h.sku_id = p.sku_id
    WHERE h.starting_inventory > 0 AND h.stockout_flag = 0
""").df()
con.close()

df["price_ratio"] = df["selling_price"] / df["base_price"]
df["log_price_ratio"] = np.log(df["price_ratio"])

print(f"Modeling rows (in-stock & uncensored): {len(df)} out of 2,880 total SKU-weeks")

# Train / Test Split (80/20) - convert categoricals BEFORE splitting
cat_cols = ["sku_id", "category", "store_cluster_id"]
for col in cat_cols:
    df[col] = df[col].astype("category")

train_df, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=df["category"])

# 2. Model A: Poisson GLM (True Causal Elasticity Estimation)
formula = "units_sold ~ log_price_ratio:C(category) + C(sku_id) + C(store_cluster_id) + week + I(week**2)"
glm_model = smf.glm(formula=formula, data=train_df, family=sm.families.Poisson()).fit()

# Compare Estimated Elasticity vs Ground Truth
elast_rows = []
for cat in df["category"].cat.categories:
    true_e = df.loc[df["category"] == cat, "true_elasticity"].mean()
    # Extract matching interaction coefficient
    param_key = [k for k in glm_model.params.index if "log_price_ratio" in k and cat in k][0]
    est_e = glm_model.params[param_key]
    elast_rows.append({
        "category": cat,
        "true_avg_elasticity": round(true_e, 2),
        "estimated_elasticity": round(est_e, 2),
        "abs_error": round(abs(true_e - est_e), 2)
    })

elast_df = pd.DataFrame(elast_rows).sort_values("estimated_elasticity")
print("\n=== 1. POISSON GLM: ESTIMATED vs. TRUE PRICE ELASTICITY ===")
print(elast_df.to_string(index=False))

# 3. Model B: LightGBM with Monotonic Price Constraints
features = ["sku_id", "category", "store_cluster_id", "week", "base_price", "price_ratio", "markdown_pct"]
# Monotonicity: price_ratio (-1: higher price -> lower demand), markdown_pct (+1: higher discount -> higher demand)
monotone_constraints = [0, 0, 0, 0, 0, -1, 1]

lgbm_model = lgb.LGBMRegressor(
    objective="poisson",
    n_estimators=250,
    learning_rate=0.05,
    max_depth=6,
    monotone_constraints=monotone_constraints,
    random_state=42,
    verbose=-1
)
lgbm_model.fit(train_df[features], train_df["units_sold"])

# 4. Evaluate Both Models on Holdout Test Set
glm_preds = glm_model.predict(test_df)
lgbm_preds = lgbm_model.predict(test_df[features])

eval_df = pd.DataFrame([
    {
        "Model": "Poisson GLM (Econometric)",
        "MAE": round(mean_absolute_error(test_df["units_sold"], glm_preds), 2),
        "RMSE": round(root_mean_squared_error(test_df["units_sold"], glm_preds), 2),
        "R2": round(r2_score(test_df["units_sold"], glm_preds), 3),
    },
    {
        "Model": "Monotonic LightGBM (ML)",
        "MAE": round(mean_absolute_error(test_df["units_sold"], lgbm_preds), 2),
        "RMSE": round(root_mean_squared_error(test_df["units_sold"], lgbm_preds), 2),
        "R2": round(r2_score(test_df["units_sold"], lgbm_preds), 3),
    }
])
print("\n=== 2. HOLDOUT TEST SET ACCURACY (20% UNSEEN DATA) ===")
print(eval_df.to_string(index=False))

# 5. Monotonicity Sanity Check on a Sample Winter Coat at Week 8
sample = test_df[test_df["category"] == "Winter Coats"].iloc[0]
check_rows = []
for md in [0.0, 0.15, 0.30, 0.50]:
    row = pd.DataFrame([{
        "sku_id": sample["sku_id"],
        "category": sample["category"],
        "store_cluster_id": sample["store_cluster_id"],
        "week": 8,
        "base_price": sample["base_price"],
        "price_ratio": 1.0 - md,
        "markdown_pct": md,
        "selling_price": round(sample["base_price"] * (1 - md), 2)
    }])
    for col in cat_cols:
        row[col] = row[col].astype(df[col].dtype)
    row["log_price_ratio"] = np.log(row["price_ratio"])
    check_rows.append({
        "markdown_pct": f"{int(md*100)}%",
        "price": row["selling_price"].iloc[0],
        "glm_pred_units": round(glm_model.predict(row).iloc[0], 2),
        "lgbm_pred_units": round(float(lgbm_model.predict(row[features])[0]), 2)
    })

print(f"\n=== 3. PRICE-DEMAND CURVE CHECK ({sample['sku_id']} | {sample['store_cluster_id']} | Week 8) ===")
print(pd.DataFrame(check_rows).to_string(index=False))

# 6. Save Models & Elasticity Table for Step 5 Optimizer
elast_df.to_csv(DATA_DIR / "elasticity_estimates.csv", index=False)
glm_model.save(str(DATA_DIR / "glm_demand.pickle"))
with open(DATA_DIR / "demand_lgbm.pkl", "wb") as f:
    pickle.dump({"model": lgbm_model, "features": features, "dtypes": {c: df[c].dtype for c in cat_cols}}, f)

print("\nModels saved successfully to data/!")