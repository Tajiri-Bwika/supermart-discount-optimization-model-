# Supermart Discount Optimization Model

Streamlit dashboard for pricing analytics, demand-proxy elasticity estimation,
profit-protected discount optimization, discount-change guardrails, and interactive
segment scenario analysis.

## Run

From this folder, the app is configured with the Conda environment:


Then open the local URL shown by Streamlit.

## Model Scope

The supplied CSV contains transaction revenue, discount, and profit, but not SKU-level
unit quantity or regular unit price. The model therefore uses

`Sales / (1 - Discount)` as a regular-price-equivalent sales proxy. Recommendations are
decision support and should be validated with controlled pricing tests before live use.
Rows with missing required model fields, such as missing discounts, are excluded and
reported in the sidebar.
