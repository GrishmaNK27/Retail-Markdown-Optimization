\# 🏷️ Retail Pricing \& Markdown Optimization Analytics



An end-to-end prescriptive pricing engine that combines \*\*SQL analytics (DuckDB)\*\*, \*\*econometric \& ML demand modeling (Poisson GLM + Monotonic LightGBM)\*\*, and \*\*Mixed-Integer Linear Programming (PuLP)\*\* to optimize seasonal clearance markdown schedules under real-world retail constraints.



\## 🎯 Business Problem

Apparel and seasonal retailers lose millions in gross margin from rigid calendar-based markdown rules (e.g., flat 30% off at Week 9)—either over-discounting fast-moving items or discounting slow-movers too late. This project optimizes the \*\*12-week markdown ladder (`0%`, `15%`, `30%`, `50%` off)\*\* per SKU and store cluster to \*\*maximize Gross Margin ($)\*\* while meeting a \*\*95% clearance target\*\*.



\## 📈 Key Results (BAU Calendar vs. MILP Optimizer)

| Metric | BAU Rule-Based | MILP Optimizer | Impact |

| :--- | :---: | :---: | :---: |

| \*\*Total Gross Margin ($)\*\* | $975,271 | \*\*$1,098,503\*\* | \*\*+$123,232 (+12.6%)\*\* |

| \*\*Gross Margin (%)\*\* | 54.7% | \*\*58.1%\*\* | \*\*+3.4 pts\*\* |

| \*\*Sell-Through Rate\*\* | 99.4% | \*\*96.2%\*\* | Clears >95% target |

| \*\*Avg Discount Depth\*\* | 17.1% | \*\*4.1%\*\* | \*\*-13.0 pts saved\*\* |



\### Estimated Price Elasticity by Category (Poisson GLM)

\- \*\*Winter Coats:\*\* `-2.15` (highly elastic — responds strongly to surgical markdowns)

\- \*\*Denim \& Trousers:\*\* `-1.86`

\- \*\*Sweaters:\*\* `-1.63`

\- \*\*Scarves \& Gloves:\*\* `-0.97` (inelastic — optimizer avoids deep discounts, driving +17.7% margin lift)



\## 🏗️ Project Architecture

```text

├── data/                        # DuckDB database, CSVs, trained models \& optimized schedules

├── notebooks/                   # Data generation notebook (60 SKUs x 4 store clusters x 12 weeks)

├── sql/                         # Retail KPI \& sell-through SQL queries

├── src/

│   ├── 02\_sql\_eda.py            # DuckDB SQL KPI extraction

│   ├── 03\_elasticity\_modeling.py# Poisson GLM vs. Monotonic LightGBM demand models

│   ├── 04\_markdown\_optimizer.py # PuLP MILP solver (monotonicity, max 2 price changes, 95% STR)

│   └── app.py                   # Interactive Streamlit + Plotly simulator dashboard

└── requirements.txt

