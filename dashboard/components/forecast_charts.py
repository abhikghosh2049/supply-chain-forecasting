import pandas as pd
import plotly.graph_objects as go


def plot_sku_forecast(sku_pd: pd.DataFrame, item_id: str) -> go.Figure:
    """Plot Actuals vs. Tweedie Forecast with P50-P90 probabilistic safety band."""
    fig = go.Figure()

    # Shaded P50-P90 uncertainty band
    fig.add_trace(
        go.Scatter(
            x=pd.concat([sku_pd["date"], sku_pd["date"][::-1]]),
            y=pd.concat([sku_pd["pred_p90"], sku_pd["pred_p50"][::-1]]),
            fill="toself",
            fillcolor="rgba(31, 119, 180, 0.18)",
            line={"color": "rgba(255,255,255,0)"},
            name="P50–P90 Safety Band",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=sku_pd["date"],
            y=sku_pd["sales"],
            mode="lines+markers",
            name="Actual Sales",
            line={"color": "#111827", "width": 2},
        )
    )

    fig.add_trace(
        go.Scatter(
            x=sku_pd["date"],
            y=sku_pd["pred_tweedie"],
            mode="lines",
            name="ML Forecast (Tweedie)",
            line={"color": "#2563EB", "width": 2.5, "dash": "dash"},
        )
    )

    fig.update_layout(
        title=f"28-Day Multi-Horizon Demand Forecast — {item_id}",
        xaxis_title="Date",
        yaxis_title="Daily Units",
        hovermode="x unified",
        template="plotly_white",
        height=420,
    )
    return fig


def plot_shap_importance(shap_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of global mean |SHAP| feature importance."""
    top = shap_df.head(12).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=top["mean_abs_shap"],
            y=top["feature"],
            orientation="h",
            marker_color="#2563EB",
        )
    )
    fig.update_layout(
        title="Top Demand Drivers (Global Mean |SHAP|)",
        xaxis_title="Mean |SHAP Value|",
        yaxis_title="Feature",
        template="plotly_white",
        height=400,
    )
    return fig