"""Streamlit dashboard for the Supermart discount optimization model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pricing_model import (
    OptimizationConfig,
    build_segment_scenario,
    category_summary,
    estimate_segment_elasticities,
    load_sales_data,
    optimize_discounts,
    prepare_sales_data,
    pricing_summary,
)


APP_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = APP_DIR / "Supermart Grocery Sales_Sales Data.csv"

st.set_page_config(
    page_title="Supermart Discount Optimizer",
    page_icon="%",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    [data-testid="stMetricValue"] {font-size: 1.75rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_default_data(path: str) -> pd.DataFrame:
    return load_sales_data(path)


def currency(value: float) -> str:
    return f"${value:,.0f}"


def percent(value: float) -> str:
    return f"{value:.1%}"


def display_recommendations(recommendations: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "Segment",
        "Action",
        "Reference Discount",
        "Recommended Discount",
        "Discount Change",
        "Elasticity Used",
        "Elasticity Source",
        "Confidence",
        "Current Profit",
        "Projected Profit",
        "Expected Profit Lift",
        "Expected Profit Lift %",
        "Guardrail",
    ]
    output = recommendations[columns].copy()
    for column in [
        "Reference Discount",
        "Recommended Discount",
        "Discount Change",
        "Expected Profit Lift %",
    ]:
        output[column] = output[column].map(lambda value: f"{value:.1%}")
    for column in ["Current Profit", "Projected Profit", "Expected Profit Lift"]:
        output[column] = output[column].map(lambda value: f"${value:,.0f}")
    output["Elasticity Used"] = output["Elasticity Used"].map(
        lambda value: f"{value:.2f}"
    )
    return output


st.title("Supermart Discount Optimization Model")
st.caption(
    "Pricing analytics, demand-proxy elasticity, constrained discount optimization, "
    "and profit protection for grocery sales."
)

with st.sidebar:
    st.header("Data")
    uploaded_file = st.file_uploader("Upload a compatible sales CSV", type=["csv"])
    try:
        if uploaded_file is None:
            data = load_default_data(str(DEFAULT_DATA_PATH))
            st.caption(f"Using `{DEFAULT_DATA_PATH.name}`")
        else:
            data = prepare_sales_data(pd.read_csv(uploaded_file))
            st.caption(f"Using uploaded file: `{uploaded_file.name}`")
        dropped_rows = data.attrs.get("dropped_rows", 0)
        source_rows = data.attrs.get("source_rows", len(data))
        if dropped_rows:
            st.warning(
                f"Using {len(data):,} of {source_rows:,} rows. "
                f"{dropped_rows:,} rows were excluded because required model fields "
                "were missing or invalid."
            )
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error(str(error))
        st.stop()

    min_date = data["Order Date"].min().date()
    max_date = data["Order Date"].max().date()
    selected_dates = st.date_input(
        "Order date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    all_categories = sorted(data["Category"].unique())
    selected_categories = st.multiselect(
        "Categories", all_categories, default=all_categories
    )

    st.header("Optimization Controls")
    segment_level = st.selectbox("Recommendation level", ["Sub Category", "Category"])
    fallback_elasticity = st.slider(
        "Fallback elasticity",
        min_value=-4.0,
        max_value=-0.2,
        value=-1.3,
        step=0.1,
        help="Used when the observed relationship is too weak or economically invalid.",
    )
    min_profit_retention = st.slider(
        "Minimum profit retention",
        min_value=0.50,
        max_value=1.00,
        value=0.95,
        step=0.01,
        format="%0.0f%%",
        help="Recommendations below this share of current segment profit are rejected.",
    )
    max_discount = st.slider(
        "Maximum allowed discount",
        min_value=0.05,
        max_value=0.50,
        value=0.35,
        step=0.01,
        format="%0.0f%%",
    )
    max_discount_change = st.slider(
        "Maximum discount move per cycle",
        min_value=0.01,
        max_value=0.35,
        value=0.10,
        step=0.01,
        format="%0.0f%%",
        help="Prevents one-step recommendations that are too abrupt for pricing operations.",
    )

if len(selected_dates) != 2:
    st.info("Choose a start and end date to continue.")
    st.stop()

start_date, end_date = selected_dates
filtered = data.loc[
    data["Order Date"].dt.date.between(start_date, end_date)
    & data["Category"].isin(selected_categories)
].copy()
if filtered.empty:
    st.warning("No transactions match the current filters.")
    st.stop()

config = OptimizationConfig(
    fallback_elasticity=fallback_elasticity,
    min_profit_retention=min_profit_retention,
    max_discount=max_discount,
    max_discount_change=max_discount_change,
)
segment_columns = (
    ["Category", "Sub Category"] if segment_level == "Sub Category" else ["Category"]
)
elasticities = estimate_segment_elasticities(filtered, segment_columns, config)
recommendations = optimize_discounts(elasticities, config)

total_sales = float(filtered["Sales"].sum())
total_profit = float(filtered["Profit"].sum())
weighted_discount = float(np.average(filtered["Discount"], weights=filtered["Sales"]))
profit_margin = total_profit / total_sales
expected_profit_lift = float(recommendations["Expected Profit Lift"].sum())
category_data = category_summary(filtered)
discount_data = pricing_summary(filtered)
monthly = (
    filtered.set_index("Order Date")
    .resample("MS")
    .agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"))
    .reset_index()
)
weighted_recommended_discount = float(
    np.average(recommendations["Recommended Discount"], weights=recommendations["Current Sales"])
)
top_recommendation_segments = recommendations["Segment"].head(3).tolist()
action_counts = recommendations["Action"].value_counts()

metric_columns = st.columns(5)
metric_columns[0].metric("Sales", currency(total_sales))
metric_columns[1].metric("Profit", currency(total_profit))
metric_columns[2].metric("Profit margin", percent(profit_margin))
metric_columns[3].metric("Sales-weighted discount", percent(weighted_discount))
metric_columns[4].metric(
    "Modeled profit opportunity",
    currency(expected_profit_lift),
    percent(expected_profit_lift / total_profit),
)

summary_tab, overview_tab, elasticity_tab, recommendation_tab, scenario_tab, method_tab = st.tabs(
    [
        "Executive Summary",
        "Pricing Analytics",
        "Elasticity",
        "Recommendations",
        "Scenario Explorer",
        "Methodology",
    ]
)

with summary_tab:
    st.subheader("Business problem")
    st.markdown(
        """
        Supermart uses discounts to drive grocery sales, but unmanaged discounting can
        erode profit faster than it grows demand. The business needs a repeatable way to
        identify which categories are over-discounted, estimate how customers respond to
        price changes, and recommend discount levels that protect margin.
        """
    )

    summary_columns = st.columns(4)
    summary_columns[0].metric("Current avg. discount", percent(weighted_discount))
    summary_columns[1].metric(
        "Recommended avg. discount",
        percent(weighted_recommended_discount),
        percent(weighted_recommended_discount - weighted_discount),
    )
    summary_columns[2].metric(
        "Segments to reduce",
        int(action_counts.get("Reduce", 0)),
        f"of {len(recommendations)}",
    )
    summary_columns[3].metric(
        "Guarded profit lift",
        currency(expected_profit_lift),
        percent(expected_profit_lift / total_profit),
    )

    st.subheader("Key insights")
    st.markdown(
        f"""
        - The filtered dataset contains **{len(filtered):,} usable transactions** across
          **{filtered['Category'].nunique()} categories** and
          **{filtered['Sub Category'].nunique()} sub-categories**.
        - Current sales-weighted discounting is **{weighted_discount:.1%}**, while the
          guarded recommendation averages **{weighted_recommended_discount:.1%}**.
        - Under the current controls, the model recommends **reducing discounts in
          {int(action_counts.get('Reduce', 0))} segments** because observed demand appears
          relatively inelastic after accounting for profit.
        - The largest modeled opportunities are:
          **{', '.join(top_recommendation_segments)}**.
        """
    )

    st.subheader("Business recommendations")
    st.markdown(
        f"""
        1. **Pilot discount reductions first.** Start with the top opportunity segments
           and cap changes at **{max_discount_change:.0%}** per pricing cycle.
        2. **Keep the profit floor active.** Maintain at least
           **{min_profit_retention:.0%}** of current segment profit before approving a
           recommendation.
        3. **Move away from blanket promotions.** Use segment-level discount rules so
           high-margin or inelastic products are not discounted as aggressively as truly
           price-sensitive products.
        4. **Improve experiment data capture.** Add SKU, units sold, regular unit price,
           promotion campaign, and competitor price fields so the next version can estimate
           causal elasticity instead of a demand proxy.
        """
    )

    st.info(
        "This is a prescriptive pricing project, so the headline business measures are "
        "profit lift, margin protection, and guardrail compliance rather than model "
        "accuracy scores."
    )

with overview_tab:
    left, right = st.columns(2)
    with left:
        st.subheader("Sales and profit by category")
        category_chart = px.bar(
            category_data,
            x="Category",
            y=["Sales", "Profit"],
            barmode="group",
            color_discrete_sequence=["#2563EB", "#16A34A"],
        )
        category_chart.update_layout(
            legend_title_text="", xaxis_title="", yaxis_title="Value", template="plotly_white"
        )
        st.plotly_chart(category_chart, use_container_width=True)

    with right:
        st.subheader("Margin by observed discount band")
        margin_chart = px.bar(
            discount_data,
            x="Discount Band",
            y="Profit Margin",
            color="Profit Margin",
            color_continuous_scale="Blues",
        )
        margin_chart.update_layout(
            xaxis_title="Discount band",
            yaxis_tickformat=".0%",
            coloraxis_showscale=False,
            template="plotly_white",
        )
        st.plotly_chart(margin_chart, use_container_width=True)

    st.subheader("Sales and profit trend")
    trend_chart = px.line(
        monthly,
        x="Order Date",
        y=["Sales", "Profit"],
        markers=True,
        color_discrete_sequence=["#2563EB", "#16A34A"],
    )
    trend_chart.update_layout(
        legend_title_text="", xaxis_title="", yaxis_title="Value", template="plotly_white"
    )
    st.plotly_chart(trend_chart, use_container_width=True)

    with st.expander("View category metrics"):
        st.dataframe(category_data, use_container_width=True, hide_index=True)

with elasticity_tab:
    st.subheader("Segment elasticity diagnostics")
    st.caption(
        "Negative elasticity means modeled demand rises when discounted price falls. "
        "Fallback values are used where the observational relationship is weak or invalid."
    )
    elasticity_chart = px.scatter(
        elasticities,
        x="Elasticity Used",
        y="Profit Margin",
        size="Current Sales",
        color="Elasticity Source",
        hover_name="Segment",
        hover_data=["Raw Elasticity", "Fit R2", "Observations"],
        color_discrete_map={
            "Empirical": "#2563EB",
            "Empirical (clipped)": "#7C3AED",
            "Fallback": "#94A3B8",
        },
    )
    elasticity_chart.update_layout(
        xaxis_title="Price elasticity used",
        yaxis_title="Observed profit margin",
        yaxis_tickformat=".0%",
        template="plotly_white",
    )
    st.plotly_chart(elasticity_chart, use_container_width=True)

    diagnostic_columns = [
        "Segment",
        "Observations",
        "Raw Elasticity",
        "Elasticity Used",
        "Fit R2",
        "Elasticity Source",
        "Confidence",
        "Reference Discount",
        "Profit Margin",
    ]
    st.dataframe(
        elasticities[diagnostic_columns],
        use_container_width=True,
        hide_index=True,
        column_config={
            "Raw Elasticity": st.column_config.NumberColumn(format="%.2f"),
            "Elasticity Used": st.column_config.NumberColumn(format="%.2f"),
            "Fit R2": st.column_config.NumberColumn(format="%.3f"),
            "Reference Discount": st.column_config.NumberColumn(format="%.1%%"),
            "Profit Margin": st.column_config.NumberColumn(format="%.1%%"),
        },
    )

with recommendation_tab:
    st.subheader("Profit-protected discount recommendations")
    st.caption(
        "Each row selects the profit-maximizing candidate that preserves at least "
        f"{min_profit_retention:.0%} of current segment profit and stays within the "
        f"{max_discount_change:.0%} discount-move guardrail."
    )
    actions = st.multiselect(
        "Show actions",
        ["Increase", "Hold", "Reduce"],
        default=["Increase", "Hold", "Reduce"],
    )
    visible_recommendations = recommendations.loc[
        recommendations["Action"].isin(actions)
    ]
    st.dataframe(
        display_recommendations(visible_recommendations),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Download recommendations CSV",
        data=recommendations.to_csv(index=False).encode("utf-8"),
        file_name="supermart_discount_recommendations.csv",
        mime="text/csv",
    )

with scenario_tab:
    st.subheader("Segment scenario explorer")
    selected_segment = st.selectbox("Segment", recommendations["Segment"].tolist())
    segment_row = recommendations.loc[
        recommendations["Segment"] == selected_segment
    ].iloc[0]
    scenario = build_segment_scenario(segment_row, config)

    scenario_metrics = st.columns(4)
    scenario_metrics[0].metric("Current discount", percent(segment_row["Reference Discount"]))
    scenario_metrics[1].metric(
        "Recommended discount", percent(segment_row["Recommended Discount"])
    )
    scenario_metrics[2].metric(
        "Expected profit lift", currency(segment_row["Expected Profit Lift"])
    )
    scenario_metrics[3].metric("Elasticity used", f"{segment_row['Elasticity Used']:.2f}")

    scenario_chart = go.Figure()
    scenario_chart.add_trace(
        go.Scatter(
            x=scenario["Candidate Discount"],
            y=scenario["Projected Profit"],
            mode="lines",
            name="Projected profit",
            line={"color": "#16A34A", "width": 3},
        )
    )
    scenario_chart.add_hline(
        y=segment_row["Profit Floor"],
        line_dash="dash",
        line_color="#DC2626",
        annotation_text="Profit floor",
    )
    scenario_chart.add_vline(
        x=segment_row["Reference Discount"],
        line_dash="dot",
        annotation_text="Current",
    )
    scenario_chart.add_vline(
        x=segment_row["Recommended Discount"],
        line_dash="dot",
        line_color="#2563EB",
        annotation_text="Recommended",
    )
    scenario_chart.update_layout(
        xaxis_title="Candidate discount",
        yaxis_title="Projected profit",
        xaxis_tickformat=".0%",
        template="plotly_white",
    )
    st.plotly_chart(scenario_chart, use_container_width=True)
    st.dataframe(scenario, use_container_width=True, hide_index=True)

with method_tab:
    st.subheader("How the model works")
    st.markdown(
        """
        1. **Pricing analytics:** aggregates sales, profit, margin, and observed discount
           performance by category and discount band.
        2. **Demand proxy:** calculates `Sales / (1 - Discount)` as regular-price-equivalent
           sales because the source file does not include units sold or regular unit price.
        3. **Elasticity:** estimates the relationship between logged price index and logged
           demand proxy for each selected segment. A configurable fallback is used when the
           observational fit is weak, positive, or unavailable.
        4. **Optimization:** simulates candidate discounts from 0% to the selected maximum.
           Demand changes according to the segment elasticity; variable cost changes with
           modeled demand.
        5. **Profit protection:** rejects candidates below the configured share of current
           segment profit, applies a maximum discount-change guardrail, and recommends
           the highest-profit feasible discount.
        """
    )
    st.info(
        "Decision support, not a causal experiment: this dataset lacks SKU, unit quantity, "
        "regular unit price, and promotion timing. Validate high-impact recommendations with "
        "controlled tests before changing live prices."
    )
    with st.expander("Preview prepared transaction data"):
        st.dataframe(filtered.head(100), use_container_width=True, hide_index=True)
