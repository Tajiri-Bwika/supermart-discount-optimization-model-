# Supermart Discount Optimization Model
Streamlit project for pricing analytics, demand-proxy elasticity,profit-protected discount optimization, and business recommendations for grocery sales.

## Business Problem
Supermart uses discounts to increase grocery sales,but excessive discounting can reduce profit even when revenue looks healthy. 

The business needs a repeatable way to answer three pricing questions:
- Which categories and sub-categories are likely over-discounted?
- How sensitive is observed demand to changes in discount level?
- What discount should be recommended while protecting profit?

This project converts transaction-level sales data into an interactive pricing decision tool for category managers.

## Dataset Overview
Source file: `Supermart Grocery Sales_Sales Data.csv`
- Source rows: 9,994
- Usable model rows: 9,974
- Excluded rows: 20 rows with missing or invalid required pricing fields
- Date range: 2015-01-03 to 2018-12-30
- Categories: 7
- Sub-categories: 23
- Key fields: `Order ID`, `Customer ID`, `Category`, `Sub Category`,
  `Order Date`, `Sales`, `Discount`, `Profit`

The dataset does not include SKU, unit quantity, regular unit price, campaign name, or
competitor price. Because of that, the model uses
`Sales / (1 - Discount)` as a regular-price-equivalent demand proxy.

## Workflow
1. **Data validation:** loads the CSV, parses dates, converts numeric fields, and excludes rows with missing required pricing values.
2. **Pricing analytics:** summarizes sales, profit, margin, and observed discounting by category and discount band.
3. **Elasticity estimation:** estimates price elasticity by segment using logged price index and logged demand proxy.
4. **Optimization:** simulates candidate discounts from 0% to the selected maximum and projects sales, cost, and profit.
5. **Profit protection:** rejects recommendations that fall below the selected profit retention floor.
6. **Business guardrail:** limits discount movement per cycle to prevent unrealistic one-step price changes.
7. **Recommendation output:** ranks segments by expected profit lift and exports a CSV of recommended discount actions.

## Key Insights from the Default Run
Using the default controls of 95% minimum profit retention, 35% maximum discount, and 10 percentage-point maximum discount movement:

- Total sales: about $15.08M
- Total profit: about $3.87M
- Profit margin: 25.6%
- Current sales-weighted discount: 22.6%
- Modeled profit opportunity: about $1.29M
- All 23 sub-categories are recommended for discount reduction under the default guardrails, suggesting current blanket discounting is likely too aggressive.
- Highest modeled profit-lift segments include Health Drinks, Soft Drinks, Biscuits, Noodles, Chocolates, Masalas, Cookies, and Mutton.
- Beverages have the strongest category margin in the default run at about 28.7%, while Oil & Masala has the lowest at about 24.4%.

## Business Recommendations
- **Reduce blanket discounting.** Use category and sub-category recommendations instead of applying similar discounts across the store.
- **Pilot reductions in high-opportunity segments.** Start with Health Drinks, Soft Drinks, Biscuits, Noodles, and Chocolates because they show the largest modeled profit lift under the default guardrails.
- **Protect margin with rules, not only dashboards.** Keep a minimum profit-retention threshold before approving discount changes.
- **Limit operational risk.** Keep the maximum discount movement guardrail active so price changes are gradual and measurable.
- **Run controlled tests before rollout.** Treat the recommendations as decision support, then validate high-impact changes with A/B tests or store-level pilots.
- **Improve future data collection.** Add SKU, units sold, regular unit price, promotion campaign, inventory, and competitor price to estimate stronger causal elasticity in the next version.

## Why There Are No Accuracy Scores
This is not a supervised prediction model where accuracy, precision, or RMSE is the main business outcome. It is a prescriptive analytics project. Success should be judged by business metrics:

- Expected profit lift
- Profit margin protection
- Discount reduction opportunity
- Guardrail compliance
- Validation results from controlled pricing tests

## Project Structure
```text
.
├── app.py                                      # Streamlit dashboard
├── pricing_model.py                            # Modeling and optimization logic
├── test_pricing_model.py                       # Unit tests
├── requirements.txt                            # Python dependencies
├── README.md                                   # Project documentation
└── Supermart Grocery Sales_Sales Data.csv      # Source dataset
```


## Model Scope and Limitations

Recommendations are decision support, not automatic pricing policy. The current CSV does not include SKU-level quantity, regular unit price, promotion timing, stockouts, or competitor prices. The dashboard is designed to make that limitation visible and to
support a practical next step: controlled pricing experiments.
