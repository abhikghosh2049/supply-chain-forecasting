"""
Phase 2 Challenger Benchmark: Temporal Fusion Transformer (PyTorch Forecasting).

Kept as an optional benchmark module so the core LightGBM + MLOps stack remains
lightweight and fast on CPU. To enable TFT training, install:
    uv add torch pytorch-forecasting lightning
"""


def train_tft_benchmark(*args, **kwargs):
    raise NotImplementedError(
        "TFT benchmark requires `torch` and `pytorch-forecasting`. "
        "Complete the end-to-end LightGBM pipeline first, then enable TFT as a challenger."
    )