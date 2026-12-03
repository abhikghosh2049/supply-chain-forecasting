import numpy as np
import polars as pl

from forecasting.config import Settings


def simulate_roi_impact(
    preds_df: pl.DataFrame,
    settings: Settings,
    holding_cost_rate_annual: float | None = None,
    stockout_cost_multiplier: float | None = None,
) -> dict[str, float]:
    """
    Translate forecast accuracy into financial impact by comparing our ML forecast
    against a naive baseline (28-day lag) across holding cost (over-forecasting)
    and stockout cost (under-forecasting).
    """
    inv_cfg = settings.inventory["inventory"]
    h_rate = (
        holding_cost_rate_annual
        if holding_cost_rate_annual is not None
        else inv_cfg["holding_cost_rate_annual"]
    )
    s_mult = (
        stockout_cost_multiplier
        if stockout_cost_multiplier is not None
        else inv_cfg["stockout_cost_multiplier"]
    )

    daily_holding_rate = h_rate / 365.0

    actual = preds_df["sales"].to_numpy()
    ml_pred = preds_df["pred_tweedie"].to_numpy()
    naive_pred = preds_df["lag_28"].to_numpy()
    price = preds_df["sell_price"].to_numpy()

    def _calc_costs(pred: np.ndarray) -> tuple[float, float]:
        over_units = np.maximum(pred - actual, 0.0)
        under_units = np.maximum(actual - pred, 0.0)
        holding_cost = float(np.sum(over_units * price * daily_holding_rate))
        stockout_cost = float(np.sum(under_units * price * s_mult))
        return holding_cost, stockout_cost

    ml_holding, ml_stockout = _calc_costs(ml_pred)
    base_holding, base_stockout = _calc_costs(naive_pred)

    ml_total = ml_holding + ml_stockout
    base_total = base_holding + base_stockout
    net_savings = base_total - ml_total
    savings_pct = (net_savings / base_total * 100.0) if base_total > 0 else 0.0

    return {
        "ml_holding_cost": round(ml_holding, 2),
        "ml_stockout_cost": round(ml_stockout, 2),
        "ml_total_cost": round(ml_total, 2),
        "baseline_holding_cost": round(base_holding, 2),
        "baseline_stockout_cost": round(base_stockout, 2),
        "baseline_total_cost": round(base_total, 2),
        "net_savings_28d": round(net_savings, 2),
        "annualized_savings_est": round(net_savings * (365.0 / 28.0), 2),
        "cost_reduction_pct": round(savings_pct, 2),
    }