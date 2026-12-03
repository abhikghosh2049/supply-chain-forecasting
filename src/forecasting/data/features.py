import polars as pl


def build_features(df: pl.DataFrame) -> pl.DataFrame:
    """Create lag, rolling, price elasticity, and calendar features without target leakage."""
    df = df.sort(["id", "date"])

    # Active SNAP indicator matched to the row's state
    df = df.with_columns(
        pl.when(pl.col("state_id") == "CA")
        .then(pl.col("snap_CA"))
        .when(pl.col("state_id") == "TX")
        .then(pl.col("snap_TX"))
        .otherwise(pl.col("snap_WI"))
        .cast(pl.Int8)
        .alias("snap_active")
    )

    # Lag & rolling sales features (strictly shifted by >= 28 days for direct 28-day horizon safety)
    df = df.with_columns(
        [
            pl.col("sales").shift(28).over("id").alias("lag_28"),
            pl.col("sales").shift(35).over("id").alias("lag_35"),
            pl.col("sales").shift(42).over("id").alias("lag_42"),
            pl.col("sales").shift(56).over("id").alias("lag_56"),
            pl.col("sales").shift(28).rolling_mean(window_size=7).over("id").alias("rmean_7_28"),
            pl.col("sales").shift(28).rolling_mean(window_size=28).over("id").alias("rmean_28_28"),
            pl.col("sales").shift(28).rolling_std(window_size=28).over("id").alias("rstd_28_28"),
            # Price momentum & relative price
            (
                pl.col("sell_price")
                / pl.col("sell_price").rolling_mean(window_size=28).over("id")
            ).alias("price_momentum_28"),
            pl.col("date").dt.day().cast(pl.Int8).alias("day_of_month"),
            (pl.col("wday").is_in([1, 2])).cast(pl.Int8).alias("is_weekend"),
        ]
    )

    # Drop initial rows where lag_56 is null
    df = df.drop_nulls(subset=["lag_56", "rmean_28_28", "price_momentum_28"])

    return df