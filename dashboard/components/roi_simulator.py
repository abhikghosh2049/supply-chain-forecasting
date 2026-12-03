import plotly.graph_objects as go


def plot_roi_comparison(roi: dict[str, float]) -> go.Figure:
    """Compare Holding vs. Stockout Cost: Naive Baseline vs. ML Pipeline."""
    categories = ["Holding Cost (Over-Forecast)", "Stockout Cost (Under-Forecast)"]
    fig = go.Figure(
        data=[
            go.Bar(
                name="Naive Baseline (Lag-28)",
                x=categories,
                y=[roi["baseline_holding_cost"], roi["baseline_stockout_cost"]],
                marker_color="#9CA3AF",
            ),
            go.Bar(
                name="ML Pipeline (LightGBM)",
                x=categories,
                y=[roi["ml_holding_cost"], roi["ml_stockout_cost"]],
                marker_color="#10B981",
            ),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="28-Day Inventory Cost Breakdown ($)",
        yaxis_title="Estimated Cost ($)",
        template="plotly_white",
        height=380,
    )
    return fig