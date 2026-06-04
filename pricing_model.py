"""Pricing analytics and guarded discount optimization for Supermart sales data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "Order ID",
    "Customer ID",
    "Category",
    "Sub Category",
    "Order Date",
    "Sales",
    "Discount",
    "Profit",
}

DISCOUNT_BINS = [-0.001, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 1.00]
DISCOUNT_LABELS = [
    "0-5%",
    "6-10%",
    "11-15%",
    "16-20%",
    "21-25%",
    "26-30%",
    "31%+",
]


@dataclass(frozen=True)
class OptimizationConfig:
    """Controls for elasticity estimation and profit-protected recommendations."""

    fallback_elasticity: float = -1.3
    min_observations: int = 30
    min_fit_r2: float = 0.02
    min_profit_retention: float = 0.95
    max_discount: float = 0.35
    max_discount_change: float | None = 0.10
    scenario_steps: int = 71


def load_sales_data(path: str | Path) -> pd.DataFrame:
    """Load and prepare a Supermart CSV file."""

    return prepare_sales_data(pd.read_csv(path))


def prepare_sales_data(raw_data: pd.DataFrame) -> pd.DataFrame:
    """Validate the source data and derive metrics used by the model."""

    data = raw_data.copy()
    data.columns = data.columns.str.strip()

    missing = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    numeric_columns = ["Sales", "Discount", "Profit"]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["Order Date"] = _parse_order_dates(data["Order Date"])

    valid_rows = (
        data[numeric_columns].notna().all(axis=1)
        & data["Order Date"].notna()
        & data["Category"].notna()
        & data["Sub Category"].notna()
        & (data["Sales"] > 0)
        & (data["Discount"] >= 0)
        & (data["Discount"] < 1)
    )
    data = data.loc[valid_rows].copy()
    if data.empty:
        raise ValueError("No valid sales rows remain after data validation.")

    data["Category"] = data["Category"].astype(str).str.strip()
    data["Sub Category"] = data["Sub Category"].astype(str).str.strip()
    data["Price Index"] = 1 - data["Discount"]
    data["Regular Price Equivalent Sales"] = data["Sales"] / data["Price Index"]
    data["Estimated Cost"] = data["Sales"] - data["Profit"]
    data["Profit Margin"] = data["Profit"] / data["Sales"]
    data["Discount Band"] = pd.cut(
        data["Discount"],
        bins=DISCOUNT_BINS,
        labels=DISCOUNT_LABELS,
        include_lowest=True,
    )
    data.attrs["source_rows"] = len(raw_data)
    data.attrs["dropped_rows"] = int((~valid_rows).sum())
    return data


def _parse_order_dates(values: pd.Series) -> pd.Series:
    """Parse order dates while preserving as many valid source rows as possible."""

    def parse(dayfirst: bool) -> pd.Series:
        try:
            return pd.to_datetime(
                values, errors="coerce", format="mixed", dayfirst=dayfirst
            )
        except (TypeError, ValueError):
            return pd.to_datetime(values, errors="coerce", dayfirst=dayfirst)

    month_first = parse(dayfirst=False)
    day_first = parse(dayfirst=True)
    if day_first.notna().sum() > month_first.notna().sum():
        return day_first
    return month_first


def pricing_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Aggregate pricing performance by observed discount band."""

    summary = (
        data.groupby("Discount Band", observed=False)
        .agg(
            Orders=("Order ID", "count"),
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Average_Discount=("Discount", "mean"),
        )
        .reset_index()
    )
    summary["Profit Margin"] = summary["Profit"] / summary["Sales"]
    summary["Sales per Order"] = summary["Sales"] / summary["Orders"]
    return summary


def category_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Aggregate headline category pricing metrics."""

    summary = (
        data.groupby("Category", as_index=False)
        .agg(
            Orders=("Order ID", "count"),
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Average_Discount=("Discount", "mean"),
        )
        .sort_values("Sales", ascending=False)
    )
    summary["Profit Margin"] = summary["Profit"] / summary["Sales"]
    return summary


def _weighted_regression(
    x: np.ndarray, y: np.ndarray, weights: np.ndarray
) -> tuple[float, float]:
    """Return slope and weighted R-squared for a simple linear regression."""

    weighted_x_mean = np.average(x, weights=weights)
    weighted_y_mean = np.average(y, weights=weights)
    denominator = np.sum(weights * (x - weighted_x_mean) ** 2)
    if denominator <= 0:
        return np.nan, np.nan

    slope = np.sum(weights * (x - weighted_x_mean) * (y - weighted_y_mean))
    slope /= denominator
    intercept = weighted_y_mean - slope * weighted_x_mean
    predictions = intercept + slope * x
    residual_sum = np.sum(weights * (y - predictions) ** 2)
    total_sum = np.sum(weights * (y - weighted_y_mean) ** 2)
    r_squared = 1 - residual_sum / total_sum if total_sum > 0 else 0.0
    return float(slope), float(r_squared)


def _estimate_proxy_elasticity(
    segment: pd.DataFrame, config: OptimizationConfig
) -> tuple[float, float, float, str]:
    """Estimate price elasticity using regular-price-equivalent sales as demand proxy."""

    binned = (
        segment.groupby("Discount", as_index=False)
        .agg(
            Demand_Proxy=("Regular Price Equivalent Sales", "median"),
            Observations=("Order ID", "count"),
        )
        .query("Demand_Proxy > 0")
    )
    raw_elasticity = np.nan
    fit_r2 = np.nan

    if len(segment) >= config.min_observations and len(binned) >= 4:
        x = np.log(1 - binned["Discount"].to_numpy(dtype=float))
        y = np.log(binned["Demand_Proxy"].to_numpy(dtype=float))
        weights = binned["Observations"].to_numpy(dtype=float)
        raw_elasticity, fit_r2 = _weighted_regression(x, y, weights)

    usable_empirical_fit = (
        np.isfinite(raw_elasticity)
        and np.isfinite(fit_r2)
        and raw_elasticity < -0.05
        and fit_r2 >= config.min_fit_r2
    )
    if usable_empirical_fit:
        elasticity = float(np.clip(raw_elasticity, -4.0, -0.20))
        source = "Empirical" if elasticity == raw_elasticity else "Empirical (clipped)"
    else:
        elasticity = config.fallback_elasticity
        source = "Fallback"

    return raw_elasticity, elasticity, fit_r2, source


def _confidence_label(source: str, fit_r2: float, observations: int) -> str:
    if source == "Fallback":
        return "Low"
    if observations >= 100 and fit_r2 >= 0.10:
        return "High"
    return "Medium"


def estimate_segment_elasticities(
    data: pd.DataFrame,
    segment_columns: Iterable[str] = ("Category", "Sub Category"),
    config: OptimizationConfig | None = None,
) -> pd.DataFrame:
    """Estimate demand-proxy elasticity and baseline metrics for each segment."""

    config = config or OptimizationConfig()
    segment_columns = list(segment_columns)
    records: list[dict[str, object]] = []

    group_key: str | list[str] = (
        segment_columns[0] if len(segment_columns) == 1 else segment_columns
    )
    for keys, segment in data.groupby(group_key, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)

        raw_elasticity, elasticity, fit_r2, source = _estimate_proxy_elasticity(
            segment, config
        )
        sales = float(segment["Sales"].sum())
        profit = float(segment["Profit"].sum())
        cost = float(segment["Estimated Cost"].sum())
        reference_discount = float(
            np.average(segment["Discount"], weights=segment["Sales"])
        )
        record: dict[str, object] = {
            column: value for column, value in zip(segment_columns, keys)
        }
        record.update(
            {
                "Segment": " > ".join(str(value) for value in keys),
                "Observations": len(segment),
                "Current Sales": sales,
                "Current Profit": profit,
                "Estimated Cost": cost,
                "Profit Margin": profit / sales if sales else np.nan,
                "Reference Discount": reference_discount,
                "Raw Elasticity": raw_elasticity,
                "Elasticity Used": elasticity,
                "Fit R2": fit_r2,
                "Elasticity Source": source,
                "Confidence": _confidence_label(source, fit_r2, len(segment)),
            }
        )
        records.append(record)

    return pd.DataFrame.from_records(records).sort_values(
        "Current Sales", ascending=False
    )


def build_segment_scenario(
    segment: pd.Series | dict[str, object],
    config: OptimizationConfig | None = None,
) -> pd.DataFrame:
    """Project sales, costs, and profits across candidate discount levels."""

    config = config or OptimizationConfig()
    reference_discount = float(segment["Reference Discount"])
    elasticity = float(segment["Elasticity Used"])
    current_sales = float(segment["Current Sales"])
    current_profit = float(segment["Current Profit"])
    estimated_cost = max(float(segment["Estimated Cost"]), 0.0)

    candidates = np.linspace(0.0, config.max_discount, config.scenario_steps)
    price_ratio = (1 - candidates) / (1 - reference_discount)
    demand_multiplier = np.power(price_ratio, elasticity)
    projected_sales = current_sales * price_ratio * demand_multiplier
    projected_cost = estimated_cost * demand_multiplier
    projected_profit = projected_sales - projected_cost
    profit_floor = max(0.0, current_profit * config.min_profit_retention)

    scenario = pd.DataFrame(
        {
            "Candidate Discount": candidates,
            "Demand Multiplier": demand_multiplier,
            "Projected Sales": projected_sales,
            "Projected Cost": projected_cost,
            "Projected Profit": projected_profit,
        }
    )
    scenario["Projected Margin"] = (
        scenario["Projected Profit"] / scenario["Projected Sales"]
    )
    scenario["Profit Floor"] = profit_floor
    if config.max_discount_change is None:
        within_change_limit = np.ones(len(scenario), dtype=bool)
    else:
        within_change_limit = (
            np.abs(scenario["Candidate Discount"] - reference_discount)
            <= config.max_discount_change + 1e-9
        )
    scenario["Within Change Limit"] = within_change_limit
    scenario["Feasible"] = (
        (scenario["Projected Profit"] >= profit_floor)
        & scenario["Within Change Limit"]
    )
    return scenario


def optimize_discounts(
    elasticities: pd.DataFrame, config: OptimizationConfig | None = None
) -> pd.DataFrame:
    """Recommend the profit-maximizing feasible discount for every segment."""

    config = config or OptimizationConfig()
    recommendations: list[dict[str, object]] = []

    for _, segment in elasticities.iterrows():
        scenario = build_segment_scenario(segment, config)
        feasible = scenario.loc[scenario["Feasible"]]
        if feasible.empty:
            best = scenario.loc[scenario["Projected Profit"].idxmax()]
            guardrail = "Review required"
        else:
            best = feasible.loc[feasible["Projected Profit"].idxmax()]
            guardrail = "Protected"

        current_discount = float(segment["Reference Discount"])
        recommended_discount = float(best["Candidate Discount"])
        discount_change = recommended_discount - current_discount
        if discount_change > 0.005:
            action = "Increase"
        elif discount_change < -0.005:
            action = "Reduce"
        else:
            action = "Hold"

        record = segment.to_dict()
        record.update(
            {
                "Recommended Discount": recommended_discount,
                "Discount Change": discount_change,
                "Action": action,
                "Projected Sales": float(best["Projected Sales"]),
                "Projected Profit": float(best["Projected Profit"]),
                "Projected Margin": float(best["Projected Margin"]),
                "Profit Floor": float(best["Profit Floor"]),
                "Expected Profit Lift": float(best["Projected Profit"])
                - float(segment["Current Profit"]),
                "Guardrail": guardrail,
            }
        )
        current_profit = float(segment["Current Profit"])
        record["Expected Profit Lift %"] = (
            record["Expected Profit Lift"] / current_profit
            if current_profit
            else np.nan
        )
        recommendations.append(record)

    return pd.DataFrame.from_records(recommendations).sort_values(
        "Expected Profit Lift", ascending=False
    )
