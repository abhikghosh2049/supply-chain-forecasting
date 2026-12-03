from contextlib import asynccontextmanager

import polars as pl
from fastapi import FastAPI

from api.routes import forecast, inventory
from forecasting.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    preds_path = settings.predictions_dir / "val_predictions.parquet"
    if preds_path.exists():
        app.state.preds_df = pl.read_parquet(preds_path)
    else:
        app.state.preds_df = pl.DataFrame()
    yield


app = FastAPI(
    title="Supply Chain Demand Forecasting & Inventory API",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(forecast.router)
app.include_router(inventory.router)


@app.get("/health")
def health_check():
    rows = app.state.preds_df.height if hasattr(app.state, "preds_df") else 0
    return {"status": "ok", "loaded_prediction_rows": rows}