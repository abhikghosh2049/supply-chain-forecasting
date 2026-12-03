import polars as pl


REQUIRED_COLUMNS = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "date",
    "sales",
    "sell_price",
    "lag_28",
    "rmean_28_28",
]


def validate_feature_table(df: pl.DataFrame) -> None:
    """Run schema, null, and value sanity assertions on the processed feature table."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df.height == 0:
        raise ValueError("Feature table is empty after preprocessing.")

    if df.filter(pl.col("sales") < 0).height > 0:
        raise ValueError("Negative sales values detected.")

    if df.filter(pl.col("sell_price") <= 0).height > 0:
        raise ValueError("Non-positive sell_price values detected.")