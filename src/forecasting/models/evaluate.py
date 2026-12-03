import numpy as np
import polars as pl


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error (standard retail demand metric)."""
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric Mean Absolute Percentage Error."""
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom > 0
    if not np.any(mask):
        return 0.0
    return float(np.mean(2.0 * np.abs(y_true[mask] - y_pred[mask]) / denom[mask]))


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Pinball (quantile) loss for probabilistic forecast intervals."""
    diff = y_true - y_pred
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def evaluate_forecasts(val_df: pl.DataFrame) -> dict[str, float]:
    """Compute overall and probabilistic forecast metrics on the validation split."""
    y_true = val_df["sales"].to_numpy()
    y_pred = val_df["pred_tweedie"].to_numpy()
    y_p50 = val_df["pred_p50"].to_numpy()
    y_p90 = val_df["pred_p90"].to_numpy()

    coverage_p90 = float(np.mean(y_true <= y_p90))

    return {
        "wape": wape(y_true, y_pred),
        "smape": smape(y_true, y_pred),
        "pinball_p50": pinball_loss(y_true, y_p50, 0.5),
        "pinball_p90": pinball_loss(y_true, y_p90, 0.9),
        "p90_coverage": coverage_p90,
    }


def evaluate_by_hierarchy(val_df: pl.DataFrame, group_col: str = "cat_id") -> pl.DataFrame:
    """Aggregate WAPE across a retail hierarchy level (e.g., cat_id or dept_id)."""
    return (
        val_df.with_columns((pl.col("sales") - pl.col("pred_tweedie")).abs().alias("abs_err"))
        .group_by(group_col)
        .agg(
            pl.col("sales").sum().alias("total_actual"),
            pl.col("pred_tweedie").sum().alias("total_pred"),
            (pl.col("abs_err").sum() / pl.col("sales").sum()).alias("wape"),
        )
        .sort("wape")
    )