import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

from forecasting.models.lgbm_forecaster import FEATURE_COLS


def compute_global_shap(
    model: lgb.LGBMRegressor,
    X_sample: pd.DataFrame,
    max_rows: int = 2000,
) -> pd.DataFrame:
    """Compute mean absolute SHAP values for global feature importance."""
    if len(X_sample) > max_rows:
        X_sample = X_sample.sample(n=max_rows, random_state=42)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample[FEATURE_COLS])

    importance = pd.DataFrame(
        {
            "feature": FEATURE_COLS,
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)

    return importance.reset_index(drop=True)


def explain_single_row(model: lgb.LGBMRegressor, row_df: pd.DataFrame) -> dict[str, float]:
    """Return feature-level SHAP contributions for a single SKU-date prediction."""
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(row_df[FEATURE_COLS])[0]
    return dict(zip(FEATURE_COLS, [float(v) for v in shap_vals]))