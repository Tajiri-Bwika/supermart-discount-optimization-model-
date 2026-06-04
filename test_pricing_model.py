"""Focused tests for the reusable pricing optimization model."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from pricing_model import (
    OptimizationConfig,
    build_segment_scenario,
    estimate_segment_elasticities,
    optimize_discounts,
    prepare_sales_data,
)


def synthetic_sales(elasticity: float = -1.5) -> pd.DataFrame:
    rows = []
    for discount in np.linspace(0.0, 0.35, 8):
        price_index = 1 - discount
        demand_proxy = 100 * price_index**elasticity
        sales = demand_proxy * price_index
        cost = demand_proxy * 0.55
        for index in range(10):
            rows.append(
                {
                    "Order ID": f"OD-{discount}-{index}",
                    "Customer ID": f"C-{index}",
                    "Category": "Food",
                    "Sub Category": "Staples",
                    "Order Date": "01/01/2025",
                    "Sales": sales,
                    "Discount": discount,
                    "Profit": sales - cost,
                }
            )
    return pd.DataFrame(rows)


class PricingModelTests(unittest.TestCase):
    def test_prepare_sales_data_derives_proxy_metrics(self) -> None:
        prepared = prepare_sales_data(synthetic_sales())
        self.assertIn("Regular Price Equivalent Sales", prepared)
        self.assertIn("Estimated Cost", prepared)
        self.assertTrue((prepared["Price Index"] > 0).all())

    def test_elasticity_estimator_recovers_synthetic_relationship(self) -> None:
        prepared = prepare_sales_data(synthetic_sales(elasticity=-1.5))
        estimates = estimate_segment_elasticities(
            prepared, ["Category", "Sub Category"]
        )
        self.assertAlmostEqual(estimates.iloc[0]["Raw Elasticity"], -1.5, places=6)
        self.assertEqual(estimates.iloc[0]["Elasticity Source"], "Empirical")

    def test_optimizer_respects_profit_floor(self) -> None:
        config = OptimizationConfig(min_profit_retention=0.98)
        prepared = prepare_sales_data(synthetic_sales())
        estimates = estimate_segment_elasticities(
            prepared, ["Category", "Sub Category"], config
        )
        recommendations = optimize_discounts(estimates, config)
        recommendation = recommendations.iloc[0]
        self.assertGreaterEqual(
            recommendation["Projected Profit"], recommendation["Profit Floor"]
        )
        scenario = build_segment_scenario(recommendation, config)
        self.assertTrue(scenario["Feasible"].any())

    def test_missing_required_column_is_rejected(self) -> None:
        incomplete = synthetic_sales().drop(columns=["Profit"])
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            prepare_sales_data(incomplete)


if __name__ == "__main__":
    unittest.main()
