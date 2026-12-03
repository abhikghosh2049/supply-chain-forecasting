from pathlib import Path

import joblib
import polars as pl
import streamlit as st
from components.forecast_charts import plot_shap_importance, plot_sku_forecast
from components.roi_simulator import plot_roi_comparison

from forecasting.config import get_settings
from forecasting.inventory.optimizer import compute_inventory_policy
from forecasting.inventory.roi import simulate_roi_impact
from forecasting.models.evaluate import evaluate_forecasts
from forecasting.models.explain import compute_global_shap
from forecasting.models.lgbm_forecaster import prepare_pandas_frame

st.set_page_config(page_title="Supply Chain Demand & Inventory Engine", layout="wide")


@st.cache_data
def load_data():
    settings = get_settings()
    preds = pl.read_parquet(settings.predictions_dir / "val_predictions.parquet")
    return settings, preds


@st.cache_resource
def load_model_bundle():
    bundle_path = Path("data/predictions/models/lgbm_bundle.joblib")
    return joblib.load(bundle_path) if bundle_path.exists() else None


settings, preds_df = load_data()
bundle = load_model_bundle()

st.title("Supply Chain Demand Forecasting & Inventory Optimization")

# --- Sidebar Controls ---
st.sidebar.header("Hierarchy Filters")
categories = ["ALL"] + sorted(preds_df["cat_id"].unique().to_list())
selected_cat = st.sidebar.selectbox("Category", categories)

filtered_df = (
    preds_df.filter(pl.col("cat_id") == selected_cat) if selected_cat != "ALL" else preds_df
)

top_skus = (
    filtered_df.group_by("item_id")
    .agg(pl.col("sales").sum().alias("total_sales"))
    .sort("total_sales", descending=True)["item_id"]
    .to_list()[:100]
)
selected_sku = st.sidebar.selectbox("Select SKU (Top 100 by Volume)", top_skus)

st.sidebar.header("Inventory & ROI Parameters")
lead_time = st.sidebar.slider("Supplier Lead Time (Days)", 1, 21, 7)
service_level = st.sidebar.slider("Target Service Level", 0.80, 0.99, 0.95, 0.01)
holding_rate = st.sidebar.slider("Annual Holding Cost Rate", 0.05, 0.50, 0.25, 0.05)
stockout_mult = st.sidebar.slider("Stockout Cost Multiplier", 0.5, 3.0, 1.5, 0.1)

# --- Top-Level KPIs ---
metrics = evaluate_forecasts(filtered_df)
roi = simulate_roi_impact(
    filtered_df,
    settings=settings,
    holding_cost_rate_annual=holding_rate,
    stockout_cost_multiplier=stockout_mult,
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("WAPE", f"{metrics['wape'] * 100:.2f}%")
k2.metric("P90 Coverage", f"{metrics['p90_coverage'] * 100:.2f}%")
k3.metric("28-Day Net Savings", f"${roi['net_savings_28d']:,.0f}")
k4.metric("Est. Annualized Savings", f"${roi['annualized_savings_est']:,.0f}", f"{roi['cost_reduction_pct']:.1f}% cost cut")

# --- Tabs ---
tab1, tab2, tab3 = st.tabs(["SKU Forecast", "Inventory Policy & ROI", "Explainability & Drift"])

with tab1:
    sku_pd = filtered_df.filter(pl.col("item_id") == selected_sku).sort("date").to_pandas()
    st.plotly_chart(plot_sku_forecast(sku_pd, selected_sku), use_container_width=True)
    st.dataframe(
        sku_pd[["date", "sales", "pred_tweedie", "pred_p50", "pred_p90", "sell_price"]],
        use_container_width=True,
    )

with tab2:
    policy_df = compute_inventory_policy(
        filtered_df, settings=settings, lead_time_days=lead_time, service_level=service_level
    )
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.subheader("Dynamic Safety Stock & Reorder Points")
        st.dataframe(
            policy_df.select(
                [
                    "item_id",
                    "dept_id",
                    "forecast_daily_mean",
                    "safety_stock",
                    "reorder_point",
                    "order_up_to_level",
                ]
            )
            .head(25)
            .to_pandas(),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(plot_roi_comparison(roi), use_container_width=True)

with tab3:
    if bundle is not None:
        with st.spinner("Computing SHAP feature attributions..."):
            val_pd = prepare_pandas_frame(filtered_df.head(1500))
            shap_df = compute_global_shap(bundle["models"]["tweedie"], val_pd)
        st.plotly_chart(plot_shap_importance(shap_df), use_container_width=True)
    else:
        st.warning("Model bundle not found. Run Phase 2 training first.")

    drift_file = settings.monitoring_dir / "data_drift_report.html"
    if drift_file.exists():
        st.success(f"Evidently AI Drift Report available at `{drift_file}`.")