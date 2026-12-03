from pydantic import BaseModel, Field


class ForecastPoint(BaseModel):
    date: str
    actual_sales: float | None = None
    pred_tweedie: float
    pred_p50: float
    pred_p90: float


class SKUForecastRequest(BaseModel):
    item_id: str = Field(..., examples=["FOODS_3_090"])
    store_id: str = Field(default="CA_1", examples=["CA_1"])
    horizon_days: int = Field(default=28, ge=1, le=28)


class SKUForecastResponse(BaseModel):
    item_id: str
    store_id: str
    total_expected_demand: float
    forecasts: list[ForecastPoint]


class BatchForecastRequest(BaseModel):
    item_ids: list[str]
    store_id: str = "CA_1"
    horizon_days: int = Field(default=28, ge=1, le=28)


class InventoryOptimizeRequest(BaseModel):
    cat_id: str | None = Field(default=None, examples=["FOODS"])
    lead_time_days: float = Field(default=7.0, ge=1.0, le=60.0)
    service_level: float = Field(default=0.95, ge=0.50, le=0.999)
    holding_cost_rate_annual: float = Field(default=0.25, ge=0.01, le=1.0)
    stockout_cost_multiplier: float = Field(default=1.5, ge=0.1, le=10.0)
    top_n: int = Field(default=20, ge=1, le=500)


class SKUInventoryPolicy(BaseModel):
    item_id: str
    dept_id: str
    cat_id: str
    forecast_daily_mean: float
    safety_stock: float
    reorder_point: float
    order_up_to_level: float


class InventoryOptimizeResponse(BaseModel):
    roi_summary: dict[str, float]
    policies: list[SKUInventoryPolicy]