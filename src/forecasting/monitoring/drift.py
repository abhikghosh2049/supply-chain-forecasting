from pathlib import Path

import polars as pl

from forecasting.config import Settings

DRIFT_COLS = ["sales", "sell_price", "lag_28", "rmean_28_28", "price_momentum_28"]


def generate_drift_report(df: pl.DataFrame, settings: Settings, sample_size: int = 20000) -> Path:
    """Compare recent validation window against historical reference window using Evidently AI."""
    val_days = settings.base["data"]["val_days"]
    max_date = df["date"].max()
    from datetime import timedelta

    cutoff_date = max_date - timedelta(days=val_days)

    ref_pd = df.filter(pl.col("date") <= cutoff_date).select(DRIFT_COLS).to_pandas()
    curr_pd = df.filter(pl.col("date") > cutoff_date).select(DRIFT_COLS).to_pandas()

    if len(ref_pd) > sample_size:
        ref_pd = ref_pd.sample(n=sample_size, random_state=42)
    if len(curr_pd) > sample_size:
        curr_pd = curr_pd.sample(n=sample_size, random_state=42)

    out_path = settings.monitoring_dir / "data_drift_report.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Handle both Evidently 0.4-0.6 and 0.7+ APIs cleanly
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref_pd, current_data=curr_pd)
        report.save_html(str(out_path))
    except ImportError:
        from evidently import Report
        from evidently.presets import DataDriftPreset

        report = Report(metrics=[DataDriftPreset()])
        my_eval = report.run(reference_data=ref_pd, current_data=curr_pd)
        my_eval.save_html(str(out_path))

    return out_path