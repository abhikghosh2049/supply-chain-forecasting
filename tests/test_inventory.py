import polars as pl

from forecasting.config import get_settings
from forecasting.inventory.optimizer import compute_inventory_policy
from forecasting.inventory.roi import simulate_roi_impact


def _sample_preds() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": ["FOODS_1_001_CA_1"] * 4,
            "item_id": ["FOODS_1_001"] * 4,
            "dept_id": ["FOODS_1"] * 4,
            "cat_id": ["FOODS"] * 4,
            "store_id": ["CA_1"] * 4,
            "sales": [10.0, 12.0, 8.0, 10.0],
            "pred_tweedie": [10.0, 11.0, 9.0, 10.0],
            "pred_p50": [9.5, 10.5, 8.5, 9.5],
            "pred_p90": [14.0, 15.0, 13.0, 14.0],
            "lag_28": [5.0, 5.0, 15.0, 5.0],
            "sell_price": [5.0, 5.0, 5.0, 5.0],
        }
    )


def test_inventory_policy_math():
    settings = get_settings()
    policy = compute_inventory_policy(_sample_preds(), settings, lead_time_days=7, service_level=0.95)
    row = policy.row(0, named=True)
    assert row["safety_stock"] > 0
    assert row["reorder_point"] > row["expected_lt_demand"]
    assert row["order_up_to_level"] > row["reorder_point"]


def test_roi_beats_naive_baseline():
    settings = get_settings()
    roi = simulate_roi_impact(_sample_preds(), settings)
    assert roi["ml_total_cost"] < roi["baseline_total_cost"]
    assert roi["net_savings_28d"] > 0