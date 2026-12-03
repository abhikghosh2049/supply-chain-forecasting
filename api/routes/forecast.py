import polars as pl
from fastapi import APIRouter, HTTPException, Request

from api.schemas import (
    BatchForecastRequest,
    ForecastPoint,
    SKUForecastRequest,
    SKUForecastResponse,
)

router = APIRouter(prefix="/forecast", tags=["Forecasting"])


@router.post("", response_model=SKUForecastResponse)
def get_sku_forecast(payload: SKUForecastRequest, request: Request):
    preds_df: pl.DataFrame = request.app.state.preds_df

    sku_df = (
        preds_df.filter(
            (pl.col("item_id") == payload.item_id) & (pl.col("store_id") == payload.store_id)
        )
        .sort("date")
        .head(payload.horizon_days)
    )

    if sku_df.height == 0:
        raise HTTPException(
            status_code=404,
            detail=f"No forecast found for item_id={payload.item_id}, store_id={payload.store_id}",
        )

    points = [
        ForecastPoint(
            date=str(row["date"]),
            actual_sales=round(float(row["sales"]), 2),
            pred_tweedie=round(float(row["pred_tweedie"]), 2),
            pred_p50=round(float(row["pred_p50"]), 2),
            pred_p90=round(float(row["pred_p90"]), 2),
        )
        for row in sku_df.iter_rows(named=True)
    ]

    total_expected = round(sum(p.pred_tweedie for p in points), 2)
    return SKUForecastResponse(
        item_id=payload.item_id,
        store_id=payload.store_id,
        total_expected_demand=total_expected,
        forecasts=points,
    )


@router.post("/batch", response_model=list[SKUForecastResponse])
def get_batch_forecast(payload: BatchForecastRequest, request: Request):
    results = []
    for item_id in payload.item_ids:
        single_req = SKUForecastRequest(
            item_id=item_id,
            store_id=payload.store_id,
            horizon_days=payload.horizon_days,
        )
        results.append(get_sku_forecast(single_req, request))
    return results