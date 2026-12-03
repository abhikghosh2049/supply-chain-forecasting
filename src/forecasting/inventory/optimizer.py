import numpy as np
import polars as pl
from scipy.stats import norm
from forecasting.config import Settings


def compute_inventory_policy(
    preds_df: pl.DataFrame,
    settings: Settings,
    lead_time_days: float | None = None,
    service_level: float | None = None,
) -> pl.DataFrame:
    """
    Calculate SKU-level dynamic Safety Stock, Reorder Point (ROP), and Order-Up-To levels.
    Uses the P90 - P50 quantile spread as a non-parametric demand uncertainty proxy,
    blended with lead-time variability.
    """
    inv_cfg = settings.inventory["inventory"]
    lt = lead_time_days if lead_time_days is not None else inv_cfg["lead_time_days"]
    lt_std = inv_cfg["lead_time_std_days"]
    sl = service_level if service_level is not None else inv_cfg["service_level"]
    review_period = inv_cfg["review_period_days"]

    z_score = float(norm.ppf(sl))
    z_p90 = float(norm.ppf(0.90))  # ≈ 1.2816

    sku_summary = (
        preds_df.group_by(["id", "item_id", "dept_id", "cat_id", "store_id"])
        .agg(
            pl.col("sales").mean().alias("actual_daily_mean"),
            pl.col("pred_tweedie").mean().alias("forecast_daily_mean"),
            pl.col("pred_p50").mean().alias("forecast_daily_p50"),
            pl.col("pred_p90").mean().alias("forecast_daily_p90"),
            pl.col("sell_price").mean().alias("avg_sell_price"),
        )
        .with_columns(
            # Implied daily demand std from P90 - P50 quantile spread
            ((pl.col("forecast_daily_p90") - pl.col("forecast_daily_p50")).clip(lower_bound=0.05) / z_p90)
            .alias("implied_daily_std")
        )
        .with_columns(
            # Lead-time demand std combining demand & lead-time uncertainty
            (
                (lt * pl.col("implied_daily_std").pow(2))
                + (pl.col("forecast_daily_mean").pow(2) * (lt_std**2))
            )
            .sqrt()
            .alias("lt_demand_std"),
            (pl.col("forecast_daily_mean") * lt).alias("expected_lt_demand"),
        )
        .with_columns(
            (pl.lit(z_score) * pl.col("lt_demand_std")).alias("safety_stock"),
        )
        .with_columns(
            (pl.col("expected_lt_demand") + pl.col("safety_stock")).alias("reorder_point"),
            (
                pl.col("forecast_daily_mean") * (lt + review_period) + pl.col("safety_stock")
            ).alias("order_up_to_level"),
        )
    )

    return sku_summary.sort("forecast_daily_mean", descending=True)