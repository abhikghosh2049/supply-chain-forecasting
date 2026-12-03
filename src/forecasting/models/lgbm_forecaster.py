from datetime import timedelta
from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import polars as pl

from forecasting.config import Settings
from forecasting.models.evaluate import evaluate_by_hierarchy, evaluate_forecasts

CAT_FEATURES = [
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "event_name_1",
    "event_type_1",
]

NUM_FEATURES = [
    "sell_price",
    "wday",
    "month",
    "year",
    "day_of_month",
    "is_weekend",
    "snap_active",
    "lag_28",
    "lag_35",
    "lag_42",
    "lag_56",
    "rmean_7_28",
    "rmean_28_28",
    "rstd_28_28",
    "price_momentum_28",
]

FEATURE_COLS = CAT_FEATURES + NUM_FEATURES


def prepare_pandas_frame(df: pl.DataFrame) -> pd.DataFrame:
    """Convert Polars DataFrame to Pandas with explicit category dtypes for LightGBM."""
    pdf = df.select(FEATURE_COLS + ["sales"]).to_pandas()
    for col in CAT_FEATURES:
        pdf[col] = pdf[col].astype("category")
    return pdf


def train_and_log_lgbm(
    df: pl.DataFrame,
    settings: Settings,
    tracking_uri: str = "sqlite:///mlflow.db",
) -> tuple[dict[str, lgb.LGBMRegressor], pl.DataFrame, dict[str, float]]:
    """Train Tweedie + Quantile (P50/P90) LightGBM models and log everything to MLflow."""
    val_days: int = settings.base["data"]["val_days"]
    max_date = df["date"].max()
    cutoff_date = max_date - timedelta(days=val_days)

    train_pl = df.filter(pl.col("date") <= cutoff_date)
    val_pl = df.filter(pl.col("date") > cutoff_date)

    train_pd = prepare_pandas_frame(train_pl)
    val_pd = prepare_pandas_frame(val_pl)

    X_train, y_train = train_pd[FEATURE_COLS], train_pd["sales"]
    X_val, y_val = val_pd[FEATURE_COLS], val_pd["sales"]

    lgbm_cfg = settings.model["lgbm"]
    early_stop = lgbm_cfg["early_stopping_rounds"]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("supply-chain-demand-forecasting")

    models: dict[str, lgb.LGBMRegressor] = {}
    artifacts_dir = Path("data/predictions/models")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(run_name="lgbm_tweedie_quantile"):
        # 1. Tweedie (Expected Mean Demand)
        tweedie_model = lgb.LGBMRegressor(**lgbm_cfg["tweedie_params"])
        tweedie_model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(early_stop, verbose=False)],
        )
        models["tweedie"] = tweedie_model
        pred_tweedie = np.clip(tweedie_model.predict(X_val), 0.0, None)

        # 2. Quantile Models (P50 & P90 for Safety Stock)
        quantile_preds: dict[str, np.ndarray] = {}
        for q in lgbm_cfg["quantiles"]:
            q_name = f"p{int(q * 100)}"
            q_params = {**lgbm_cfg["quantile_params"], "alpha": q}
            q_model = lgb.LGBMRegressor(**q_params)
            q_model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(early_stop, verbose=False)],
            )
            models[q_name] = q_model
            quantile_preds[f"pred_{q_name}"] = np.clip(q_model.predict(X_val), 0.0, None)

        # Ensure P90 >= P50 monotonicity
        quantile_preds["pred_p90"] = np.maximum(
            quantile_preds["pred_p90"], quantile_preds["pred_p50"]
        )

        # Attach predictions to validation Polars DataFrame
        val_preds_pl = val_pl.with_columns(
            [
                pl.Series("pred_tweedie", pred_tweedie, dtype=pl.Float32),
                pl.Series("pred_p50", quantile_preds["pred_p50"], dtype=pl.Float32),
                pl.Series("pred_p90", quantile_preds["pred_p90"], dtype=pl.Float32),
            ]
        )

        # Evaluate & log metrics
        metrics = evaluate_forecasts(val_preds_pl)
        cat_metrics = evaluate_by_hierarchy(val_preds_pl, "cat_id")

        mlflow.log_params(
            {
                "store_ids": ",".join(settings.base["data"]["store_ids"]),
                "val_days": val_days,
                "train_rows": len(X_train),
                "val_rows": len(X_val),
                "tweedie_variance_power": lgbm_cfg["tweedie_params"]["tweedie_variance_power"],
            }
        )
        mlflow.log_metrics(metrics)

        # Save local model bundle + validation predictions
        bundle_path = artifacts_dir / "lgbm_bundle.joblib"
        joblib.dump({"models": models, "feature_cols": FEATURE_COLS, "cat_features": CAT_FEATURES}, bundle_path)
        mlflow.log_artifact(str(bundle_path), artifact_path="models")

        val_preds_path = settings.predictions_dir / "val_predictions.parquet"
        val_preds_pl.write_parquet(val_preds_path)

        print("\n--- Validation Metrics ---")
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")
        print("\n--- Category WAPE ---")
        print(cat_metrics)

    return models, val_preds_pl, metrics