import polars as pl
from fastapi import APIRouter, HTTPException, Request

from api.schemas import (
    InventoryOptimizeRequest,
    InventoryOptimizeResponse,
    SKUInventoryPolicy,
)
from forecasting.inventory.optimizer import compute_inventory_policy
from forecasting.inventory.roi import simulate_roi_impact

router = APIRouter(prefix="/inventory", tags=["Inventory Optimization"])


@router.post("/optimize", response_model=InventoryOptimizeResponse)
def optimize_inventory(payload: InventoryOptimizeRequest, request: Request):
    preds_df: pl.DataFrame = request.app.state.preds_df
    settings = request.app.state.settings

    filtered_df = (
        preds_df.filter(pl.col("cat_id") == payload.cat_id) if payload.cat_id else preds_df
    )
    if filtered_df.height == 0:
        raise HTTPException(status_code=404, detail=f"No records for cat_id={payload.cat_id}")

    policy_df = compute_inventory_policy(
        filtered_df,
        settings=settings,
        lead_time_days=payload.lead_time_days,
        service_level=payload.service_level,
    ).head(payload.top_n)

    roi = simulate_roi_impact(
        filtered_df,
        settings=settings,
        holding_cost_rate_annual=payload.holding_cost_rate_annual,
        stockout_cost_multiplier=payload.stockout_cost_multiplier,
    )

    policies = [
        SKUInventoryPolicy(
            item_id=row["item_id"],
            dept_id=row["dept_id"],
            cat_id=row["cat_id"],
            forecast_daily_mean=round(float(row["forecast_daily_mean"]), 2),
            safety_stock=round(float(row["safety_stock"]), 2),
            reorder_point=round(float(row["reorder_point"]), 2),
            order_up_to_level=round(float(row["order_up_to_level"]), 2),
        )
        for row in policy_df.iter_rows(named=True)
    ]

    return InventoryOptimizeResponse(roi_summary=roi, policies=policies)