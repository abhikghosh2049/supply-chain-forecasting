# Supply Chain Demand Forecasting & Inventory Optimization Engine

An end-to-end MLOps pipeline built on the **Walmart M5 Forecasting** dataset that predicts 28-day SKU-level demand using probabilistic gradient boosting, calculates dynamic safety stock and reorder points, and translates forecast accuracy directly into holding vs. stockout cost savings.

---

## Key Results (`CA_1` Store — 28-Day Validation Split)

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Overall WAPE** | **73.79%** | Category WAPE: Foods `67.15%`, Household `82.30%`, Hobbies `95.19%` |
| **P90 Quantile Coverage** | **89.48%** | Calibrated 90th-percentile upper bound for safety-stock sizing |
| **28-Day Net Cost Savings** | **\$51,117** | vs. 28-day naive lag baseline (holding + stockout costs) |
| **Est. Annualized Savings** | **\$666,351** | **16.9% total inventory cost reduction** on a single store slice |

---

## Architecture & Tech Stack

| Layer | Technologies | Responsibility |
| :--- | :--- | :--- |
| **Data & Feature Engineering** | Polars, PyArrow (Parquet) | Wide-to-long unpivoting, calendar/SNAP/price joins, leakage-safe 28–56d lags & rolling windows |
| **ML Core & Explainability** | LightGBM, Scikit-learn, SHAP | Global Tweedie (expected demand) + Quantile (P50/P90) models with `TreeExplainer` attributions |
| **Inventory & ROI Engine** | NumPy, SciPy | Dynamic Safety Stock, Reorder Point (ROP), Order-Up-To levels, and cost simulation |
| **MLOps & Monitoring** | MLflow, Prefect, Evidently AI | Experiment/metric tracking, orchestrated training & batch flows, HTML data drift reports |
| **Serving & BI Dashboard** | FastAPI, Pydantic v2, Streamlit, Plotly | REST endpoints for on-demand/batch forecasts & ROI; interactive SKU fan charts & sliders |
| **Containerization & CI/CD** | Docker, Docker Compose, pytest, Ruff, GitHub Actions | Multi-service deployment (`api` + `dashboard`), automated linting, and unit/API tests |

---

## Project Structure

```text
supply-chain-forecasting/
├── .github/workflows/ci.yml             # Ruff lint + pytest CI pipeline
├── configs/
│   ├── base.yaml                        # Store slice, horizon (28d), and data paths
│   ├── model_lgbm.yaml                  # Tweedie & Quantile (P50/P90) hyperparameters
│   └── inventory.yaml                   # Lead time, service level, holding & stockout rates
├── src/forecasting/
│   ├── config.py                        # Pydantic settings & YAML loader
│   ├── data/                            # Polars ingestion, lag/rolling features, validation
│   ├── models/                          # LightGBM forecaster, WAPE/SMAPE/Pinball eval, SHAP
│   ├── inventory/                       # Safety stock/ROP optimizer & ROI simulator
│   ├── monitoring/                      # Evidently AI data drift report generator
│   └── pipelines/                       # Prefect training & batch inventory flows
├── api/                                 # FastAPI app, Pydantic schemas, /forecast & /inventory routes
├── dashboard/                           # Streamlit BI app & Plotly chart components
├── docker/                              # Dockerfile.api, Dockerfile.dashboard, docker-compose.yml
├── tests/                               # pytest unit & FastAPI TestClient suites
└── pyproject.toml                       # uv dependency & tool configuration
