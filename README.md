# ⚡ GridSense AI: Probabilistic Electricity Forecasting, SHAP Explainability & ESS Battery Arbitrage

[![Python 3.10+](https://shields.io)](https://python.org)
[![FastAPI](https://shields.io)](https://tiangolo.com)
[![XGBoost](https://shields.io)](https://readthedocs.io)
[![Next.js](https://shields.io)](https://nextjs.org)
[![License: MIT](https://shields.io)](LICENSE)

**GridSense AI** is an end-to-end, decoupled machine learning and energy optimization platform designed to forecast short-horizon electricity demand, quantify peak-load risk using **probabilistic quantile regression (`P10 / P50 / P90`)**, audit predictions in real time via **Game-Theoretic SHAP values**, and optimize **Energy Storage System (ESS) battery dispatch** against Time-of-Use (ToU) tariffs in Ghana Cedis (**GHS**).

> **Why Probabilistic Forecasting Matters:** Single-point predictions hide operational risk. By predicting a calibrated 80% confidence band (`[P10, P90]`) alongside the median (`P50`), GridSense AI sizes backup battery reserves against worst-case evening demand ceilings (`P90`) while projecting realistic monthly utility bills (`P50`).

---

## 📐 System Architecture

The platform enforces strict separation of concerns across offline ML pipelines, pure domain physics/economics modules, an asynchronous FastAPI inference microservice, and a Next.js/Recharts observability dashboard:

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                   OFFLINE DATA & ML ENGINEERING PIPELINE                   │
│                                                                            │
│  [UCI Smart Meter (2.07M Rows)] ─┐                                         │
│                                  ├─► [ml_pipeline/ingest.py]               │
│  [Open-Meteo Weather API] ───────┘    • Physical bounds & Riemann kW→kWh   │
│                                       • Outputs: hourly & 1-min streams    │
│                                                 │                          │
│                                                 ▼                          │
│                                      [ml_pipeline/features.py]             │
│                                       • Unit Circle (S¹) time embeddings   │
│                                       • Causal lags (F_{t-1}) & ReLU HVAC  │
│                                                 │                          │
│                                                 ▼                          │
│                                    [ml_pipeline/train_quantiles.py]        │
│                                     • Pinball Loss XGBoost (P10, P50, P90) │
│                                     • SHAP TreeExplainer + Drift Snapshot  │
└─────────────────────────────────────────────────┬──────────────────────────┘
                                                  │ Frozen Model Artifacts
                                                  │ (models/*.json, .joblib)
                                                  ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                   PRODUCTION INFERENCE & DOMAIN ENGINE                     │
│                                                                            │
│  ┌──────────────────────┐       ┌───────────────────────────────────────┐  │
│  │  Pure Domain Core    │       │     FastAPI Microservice (Port 8000)  │  │
│  │  • tariffs.py (GHS)  │◄─────►│  • POST /api/v1/forecast/24h          │  │
│  │  • optimizer.py (ESS)│       │  • GET  /api/v1/telemetry/live        │  │
│  │  • telemetry_physics │       │  • GET  /api/v1/drift/audit           │  │
│  │  • drift_monitor.py  │       │  • GET  /api/v1/system/logs           │  │
│  └──────────────────────┘       └───────────────────┬───────────────────┘  │
└─────────────────────────────────────────────────────┼──────────────────────┘
                                                      │ REST / JSON (< 25ms)
                                                      ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                NEXT.JS + TYPESCRIPT + RECHARTS DASHBOARD (Port 3000)       │
│                                                                            │
│  [Telemetry Inputs Sidebar] ──► 5 Operational Views:                       │
│   1. Live Telemetry      2. Quantile Forecast & SHAP   3. ESS Arbitrage    │
│   4. Model Drift & PSI   5. Live System Audit Logs                         │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Empirical Validation & Model Benchmarks

Evaluated on a strictly chronological, unseen **10% future holdout test set** (3,403 consecutive hours) with zero random shuffling or future data leakage:

| Model / Metric | Objective / Formula | Test Score | Operational Interpretation |
| :--- | :--- | :--- | :--- |
| **P10 Quantile Model** | Asymmetric Pinball Loss ($\alpha = 0.10$) | **`0.0541`** | Optimistic base-load floor (10th percentile). |
| **P50 Median Model** | Symmetric Pinball Loss ($\alpha = 0.50$) | **`0.1487`** | Median trajectory used for monthly GHS billing projections. |
| **P90 Ceiling Model** | Asymmetric Pinball Loss ($\alpha = 0.90$) | **`0.0891`** | Penalizes under-predictions 9× harder; sizes ESS peak-shaving reserves. |
| **P50 Point MAE** | $\frac{1}{N}\sum \vert{}y_i - \hat{y}_i\vert{}$ | **`0.2973 kWh`** | Mean absolute error across unseen test hours. |
| **80% Interval Coverage** | $\frac{1}{N}\sum \mathbb{I}(\hat{y}_{\text{P10}} \le y_i \le \hat{y}_{\text{P90}})$ | **`82.75%`** | Well-calibrated uncertainty band (target: `~80.0%`). |

---

## 🧮 Mathematical & Engineering Highlights

1. **Topological Unit Circle Time Embedding ($S^1$):**
   * Projects cyclical hour ($h \in [0, 23]$) and month ($m \in [1, 12]$) onto $S^1 \subset \mathbb{R}^2$ via $\Phi(h) = \big(\sin\frac{2\pi h}{24}, \cos\frac{2\pi h}{24}\big)$. Pairing orthogonal $\sin$ and $\cos$ makes the mapping bijective and preserves distance invariance across midnight ($d(23:00, 00:00) \approx 0.261$).
2. **Strict Stochastic Filtration ($\mathcal{F}_{t-1}$) & Leakage Prevention:**
   * All rolling moments (`rolling_mean_24h`, `rolling_std_24h`, `rolling_max_24h`) apply a causal backshift $L^1$ (`.shift(1)`) prior to window aggregation, ensuring $\hat{y}_t = \mathbb{E}[y_t \mid \mathcal{F}_{t-1}]$ never conditions on $y_t$.
3. **Thermodynamic Piecewise-Linear Splines:**
   * Isolates HVAC compressor and electric heating loads outside the $18^\circ\text{C}–22^\circ\text{C}$ comfort deadband using ReLU basis functions $B_{\text{cool}}(T) = \max(0, T - 22)$ and $B_{\text{heat}}(T) = \max(0, 18 - T)$ paired with a bilinear enthalpy interaction ($T \cdot \text{RH}$).
4. **Energy-Balanced ESS Battery Arbitrage (`core/optimizer.py`):**
   * Models a 100 kWh LiFePO4 battery ($\eta_{\text{rt}} = 92.4\%$, $\text{SoC} \in [15\%, 95\%]$) that discharges during expensive evening peak hours (`18:00–22:00` @ `GHS 1.90/kWh`) and recharges strictly the required energy during off-peak hours (`00:00–05:00` @ `GHS 0.85/kWh`).
5. **Statistical Concept & Data Drift Monitoring (`ml_pipeline/drift_monitor.py`):**
   * Runs continuous **Two-Sample Kolmogorov-Smirnov (KS) Tests** ($D_{n,m} = \sup_x \vert{}F_{\text{train}}(x) - F_{\text{live}}(x)\vert{}$) and **Population Stability Index (PSI)** checks across decile bins to alert engineers when facility load distributions shift beyond training baselines.

---

## 🗂️ Repository Structure

```text
GridSense AI/
├── api/
│   ├── main.py                  # FastAPI lifespan server, non-crossing quantile inference & SHAP endpoints
│   ├── schemas.py               # Pydantic v2 request/response data contracts
│   └── weather_client.py        # Live Open-Meteo 24h forecast client with tropical diurnal fallback
├── core/
│   ├── optimizer.py             # Energy-conserving ESS battery charge/discharge dispatch solver
│   ├── tariffs.py               # Progressive PURC/ECG tiered billing calculator (GHS)
│   └── telemetry_physics.py     # AC Complex Power Triangle (kVA, Power Factor cos φ, voltage sag checks)
├── ml_pipeline/
│   ├── ingest.py                # 2.07M-row UCI smart-meter cleaner, Riemann resampler & weather fusion
│   ├── features.py              # Circular topology, causal lag/rolling features & ReLU thermal splines
│   ├── train_quantiles.py       # P10/P50/P90 XGBoost training + SHAP TreeExplainer serialization
│   └── drift_monitor.py         # KS-Test & PSI statistical drift auditing engine
├── frontend/
│   └── src/
│       ├── app/page.tsx         # 5-tab Next.js + Recharts enterprise dark dashboard
│       └── lib/apiClient.ts     # Typed HTTP client with automatic range-band formatting
├── models/                      # Serialized xgb_p10.json, xgb_p50.json, xgb_p90.json & model_registry.json
└── data/                        # Immutable raw logs & processed Parquet feature stores (git-ignored)
```

---

## 🚀 Quickstart Guide

### 1. Backend & ML Pipeline Setup
```bash
# Install Python dependencies
pip install pandas numpy requests pyarrow xgboost scikit-learn shap joblib scipy fastapi uvicorn

# Run the offline data & training pipeline (requires UCI household_power_consumption.txt in data/raw/)
python ml_pipeline/ingest.py
python ml_pipeline/features.py
python ml_pipeline/train_quantiles.py

# Boot the FastAPI inference microservice on Port 8000
uvicorn api.main:app --reload --port 8000
```
