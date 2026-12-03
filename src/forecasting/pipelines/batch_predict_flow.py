import polars as pl
from prefect import flow, task

from forecasting.config import Settings, get_settings
from forecasting.inventory.optimizer import compute_inventory_policy
from forecasting.inventory.roi import simulate_roi_impact


@task(name="compute-inventory-policy")
def inventory_task(preds_df: pl.DataFrame, settings: Settings) -> pl.DataFrame:
    policy_df = compute_inventory_policy(preds_df, settings)
    policy_df.write_parquet(settings.predictions_dir / "inventory_policy.parquet")
    return policy_df


@task(name="simulate-roi")
def roi_task(preds_df: pl.DataFrame, settings: Settings) -> dict[str, float]:
    return simulate_roi_impact(preds_df, settings)


@flow(name="supply-chain-batch-inventory-flow")
def batch_inventory_flow(config_dir: str = "configs"):
    settings = get_settings(config_dir)
    preds_df = pl.read_parquet(settings.predictions_dir / "val_predictions.parquet")
    policy_df = inventory_task(preds_df, settings)
    roi = roi_task(preds_df, settings)
    print("\n--- Inventory Policy Sample (Top 5 SKUs) ---")
    print(policy_df.head(5))
    print("\n--- 28-Day ROI vs Naive Baseline ---")
    for k, v in roi.items():
        print(f"{k}: {v}")
    return roi


if __name__ == "__main__":
    batch_inventory_flow()