import polars as pl
from prefect import flow, task

from forecasting.config import Settings, get_settings
from forecasting.data.features import build_features
from forecasting.data.ingest import ingest_m5_data
from forecasting.data.validation import validate_feature_table
from forecasting.models.lgbm_forecaster import train_and_log_lgbm
from forecasting.monitoring.drift import generate_drift_report


@task(name="ingest-and-featurize")
def prepare_data_task(settings: Settings) -> pl.DataFrame:
    raw_df = ingest_m5_data(settings)
    feat_df = build_features(raw_df)
    validate_feature_table(feat_df)
    feat_df.write_parquet(settings.processed_dir / "features.parquet")
    return feat_df


@task(name="train-lgbm-models")
def train_task(df: pl.DataFrame, settings: Settings):
    return train_and_log_lgbm(df, settings)


@task(name="generate-drift-report")
def drift_task(df: pl.DataFrame, settings: Settings):
    return generate_drift_report(df, settings)


@flow(name="supply-chain-training-pipeline")
def training_flow(config_dir: str = "configs"):
    settings = get_settings(config_dir)
    df = prepare_data_task(settings)
    _, _val_preds, metrics = train_task(df, settings)
    drift_path = drift_task(df, settings)
    print(f"Training flow complete. Drift report saved to: {drift_path}")
    return metrics


if __name__ == "__main__":
    training_flow()