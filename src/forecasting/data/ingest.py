from pathlib import Path

import polars as pl

from forecasting.config import Settings


def ingest_m5_data(settings: Settings) -> pl.DataFrame:
    """Load M5 CSVs, filter to target stores/days, melt to long format, and join calendar & prices."""
    raw_dir: Path = settings.raw_dir
    store_ids: list[str] = settings.base["data"]["store_ids"]
    max_days: int = settings.base["data"]["max_days"]

    sales_path = raw_dir / "sales_train_validation.csv"
    calendar_path = raw_dir / "calendar.csv"
    prices_path = raw_dir / "sell_prices.csv"

    # 1. Read sales and filter to target stores
    sales_df = pl.read_csv(sales_path).filter(pl.col("store_id").is_in(store_ids))

    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    day_cols = [c for c in sales_df.columns if c.startswith("d_")]
    selected_days = day_cols[-max_days:]

    # 2. Wide-to-long unpivot
    long_df = sales_df.select(id_cols + selected_days).unpivot(
        index=id_cols,
        on=selected_days,
        variable_name="d",
        value_name="sales",
    )

    # 3. Join calendar (dates, events, SNAP)
    calendar_df = pl.read_csv(calendar_path).select(
        [
            "d",
            pl.col("date").str.to_date("%Y-%m-%d"),
            "wm_yr_wk",
            "wday",
            "month",
            "year",
            "event_name_1",
            "event_type_1",
            "snap_CA",
            "snap_TX",
            "snap_WI",
        ]
    )

    df = long_df.join(calendar_df, on="d", how="left")

    # 4. Join weekly sell prices
    prices_df = pl.read_csv(prices_path).filter(pl.col("store_id").is_in(store_ids))
    df = df.join(prices_df, on=["store_id", "item_id", "wm_yr_wk"], how="left")

    # 5. Drop rows before an item was first sold (missing sell_price) & sort chronologically
    df = (
        df.filter(pl.col("sell_price").is_not_null())
        .with_columns(
            pl.col("sales").cast(pl.Float32),
            pl.col("sell_price").cast(pl.Float32),
            pl.col("event_name_1").fill_null("None"),
            pl.col("event_type_1").fill_null("None"),
        )
        .sort(["id", "date"])
    )

    return df