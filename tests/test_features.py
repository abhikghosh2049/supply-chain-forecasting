from datetime import date, timedelta

import polars as pl

from forecasting.data.features import build_features
from forecasting.data.validation import validate_feature_table


def test_build_features_no_leakage_and_valid_schema():
    n_days = 70
    start = date(2025, 1, 1)
    df = pl.DataFrame(
        {
            "id": ["FOODS_1_001_CA_1"] * n_days,
            "item_id": ["FOODS_1_001"] * n_days,
            "dept_id": ["FOODS_1"] * n_days,
            "cat_id": ["FOODS"] * n_days,
            "store_id": ["CA_1"] * n_days,
            "state_id": ["CA"] * n_days,
            "date": [start + timedelta(days=i) for i in range(n_days)],
            "sales": [float(i % 10 + 1) for i in range(n_days)],
            "sell_price": [4.99] * n_days,
            "wday": [(i % 7) + 1 for i in range(n_days)],
            "month": [1] * n_days,
            "year": [2025] * n_days,
            "event_name_1": ["None"] * n_days,
            "event_type_1": ["None"] * n_days,
            "snap_CA": [1] * n_days,
            "snap_TX": [0] * n_days,
            "snap_WI": [0] * n_days,
        }
    )

    feat_df = build_features(df)
    validate_feature_table(feat_df)

    # First 56 rows dropped due to lag_56
    assert feat_df.height == n_days - 56
    assert "snap_active" in feat_df.columns
    assert feat_df["snap_active"].to_list() == [1] * (n_days - 56)