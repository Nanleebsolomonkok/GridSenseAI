
from collections import deque               # Fixed-size in-memory ring buffer to store live API audit logs
from contextlib import asynccontextmanager  # Manages startup & shutdown lifecycle of ML models in RAM
import json                                 # Loads model_registry.json metadata and feature order
import time                                 # High-precision timer (perf_counter) to measure latency in ms
import joblib                               # Loads our serialized SHAP TreeExplainer object
import numpy as np                          # Used for trigonometric sin/cos circular time projections
import pandas as pd                         # Builds 1-row DataFrames matching our exact 22-column schema
import xgboost as xgb                       # Loads our saved P10, P50, and P90 gradient boosted tree models
from fastapi import FastAPI                 # Modern high-performance asynchronous web framework
from fastapi.middleware.cors import CORSMiddleware  # Enables cross-origin requests from Next.js/React

# Import our Pydantic data contracts (Phase 4) and pure domain math engines (Phase 3 & 5)
from api.schemas import (
    ForecastRequest,
    ForecastResponse,
    HourlyQuantilePoint,
    ShapFeatureContribution,
)
from api.weather_client import get_24h_weather_forecast
from core.optimizer import get_hourly_tou_tariff_ghs, optimize_24h_battery_dispatch
from core.tariffs import calculate_tiered_bill_ghs
from core.telemetry_physics import compute_ac_power_metrics
from ml_pipeline.drift_monitor import evaluate_data_drift

# Global dictionary holding loaded models in RAM so we never reload from disk on every HTTP request
ML_STATE = {}

# Ring buffer keeping the most recent 100 structured system logs for the 'System Logs' tab
SYSTEM_LOGS = deque(maxlen=100)
TELEMETRY_CURSOR = {"offset": 0}



def log_event(level: str, component: str, message: str):
    """Appends a timestamped structured log entry to our in-memory observability stream."""
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    SYSTEM_LOGS.appendleft(f"[{timestamp}] [{level}] [{component}] {message}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifecycle manager that runs ONCE when FastAPI boots up:
      1. Loads all 3 XGBoost quantile models (P10, P50, P90) into RAM.
      2. Loads the pre-fitted SHAP TreeExplainer for sub-10ms local explanations.
      3. Loads model_registry.json (metrics & exact column order) and telemetry Parquet buffers.
    """
    log_event("INFO", "startup", "Loading P10, P50, P90 XGBoost artifacts into memory...")
    for q in ["p10", "p50", "p90"]:
        model = xgb.XGBRegressor()
        model.load_model(f"models/xgb_{q}.json")
        ML_STATE[q] = model

    ML_STATE["shap_explainer"] = joblib.load("models/shap_explainer.joblib")

    with open("models/model_registry.json", "r") as f:
        ML_STATE["registry"] = json.load(f)

    # Load 1-minute resolution telemetry stream & hourly feature store for live endpoints
    ML_STATE["live_stream"] = pd.read_parquet("data/processed/live_telemetry_stream.parquet")
    ML_STATE["feature_store"] = pd.read_parquet("data/processed/gridsense_features_v1.parquet")

    log_event("INFO", "startup", "All models, SHAP explainer, and telemetry buffers ready.")
    yield

    # Clean up memory gracefully on server shutdown
    ML_STATE.clear()


# Initialize FastAPI application with interactive Swagger UI at http://127.0.0
app = FastAPI(
    title="GridSense AI Inference Microservice",
    description="Probabilistic Electricity Forecasting, SHAP Explainability & ESS Arbitrage API",
    version="3.1.0",
    lifespan=lifespan,
)

# Enable CORS so a local or cloud-hosted React/Next.js frontend can call this API without browser blocks
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def build_single_feature_row(
    hour: int,
    dow: int,
    month: int,
    lag_1h: float,
    lag_2h: float,
    lag_24h: float,
    rolling_mean: float,
    temp_c: float,
    humidity_pct: float,
    lag_3h: float | None = None,
    rolling_std: float | None = None,
    rolling_max: float | None = None,
) -> pd.DataFrame:
    """
    Constructs a 1-row DataFrame matching the exact 22-column mathematical feature schema
    engineered in ml_pipeline/features.py.
    """
    effective_lag_3h = lag_2h if lag_3h is None else lag_3h
    effective_rolling_std = round(rolling_mean * 0.25, 4) if rolling_std is None else round(rolling_std, 4)
    effective_rolling_max = (
        round(max(lag_1h, lag_24h, rolling_mean * 1.4), 4)
        if rolling_max is None
        else round(rolling_max, 4)
    )

    row = {
        # 1. Calendar & Topological Unit Circle (S^1) Embeddings
        "hour": hour,
        "day_of_week": dow,
        "month": month,
        "is_weekend": int(dow >= 5),
        "hour_sin": np.sin(2 * np.pi * hour / 24.0),
        "hour_cos": np.cos(2 * np.pi * hour / 24.0),
        "month_sin": np.sin(2 * np.pi * (month - 1) / 12.0),
        "month_cos": np.cos(2 * np.pi * (month - 1) / 12.0),

        # 2. Causal Autoregressive Lags (y_{t-k})
        "lag_1h": lag_1h,
        "lag_2h": lag_2h,
        "lag_3h": effective_lag_3h,
        "lag_24h": lag_24h,
        "lag_168h": lag_24h,

        # 3. Causal Rolling Momentum & First-Order Backward Finite Difference (dy/dt)
        "rolling_mean_24h": rolling_mean,
        "rolling_std_24h": effective_rolling_std,
        "rolling_max_24h": effective_rolling_max,
        "diff_1h": lag_1h - lag_2h,

        # 4. Thermodynamic Weather & Piecewise ReLU Spline Features
        "temp_c": temp_c,
        "humidity_pct": humidity_pct,
        "cooling_degree": max(0.0, temp_c - 22.0),
        "heating_degree": max(0.0, 18.0 - temp_c),
        "temp_humidity_idx": temp_c * (humidity_pct / 100.0),
    }

    # Enforce exact column order from model_registry.json so XGBoost never misaligns features
    ordered_cols = ML_STATE["registry"]["features"]
    return pd.DataFrame([row])[ordered_cols]

@app.get("/")
def root():
    """Root landing endpoint confirming the GridSense AI microservice is running."""
    return {"service": "GridSense AI Inference Microservice", "status": "online", "docs": "/docs"}

@app.get("/api/v1/health")
def health_check():
    """Health check endpoint used by Docker, load balancers, and the top status badge."""
    return {
        "status": "online",
        "model_version": "v3.1-Quantile",
        "metrics": ML_STATE["registry"]["metrics"],
    }


@app.post("/api/v1/forecast/24h", response_model=ForecastResponse)
def generate_24h_forecast(req: ForecastRequest):
    """
    Core probabilistic inference & optimization endpoint:
      1. Pulls 24h weather forecast for facility coordinates (default: Tarkwa, Ghana).
      2. Predicts P10, P50, P90 demand across the next 24 hours with non-crossing monotonicity.
      3. Computes exact Shapley (SHAP) feature attributions for the immediate next hour.
      4. Runs tiered GHS billing math and ESS battery peak-shaving optimization.
    """
    t_start = time.perf_counter()

    # Step 1: Fetch 24-hour weather trajectory aligned to the requested start hour
    weather_24h = get_24h_weather_forecast(req.latitude, req.longitude, start_hour=req.target_hour)

    # Step 2: Generate 24-hour probabilistic forecast with evolving rolling window & lags
    forecast_points = []
    curr_l1, curr_l2, curr_l3 = req.lag_1h, req.lag_2h, req.lag_2h
    rolling_window = deque([req.rolling_mean_24h] * 24, maxlen=24)
    rolling_window[0] = req.lag_24h
    rolling_window[-2] = req.lag_2h
    rolling_window[-1] = req.lag_1h

    for step in range(24):
        h = (req.target_hour + step) % 24
        dow = (req.day_of_week + ((req.target_hour + step) // 24)) % 7
        w = weather_24h[step]
        curr_rolling_mean = req.rolling_mean_24h if step == 0 else float(np.mean(rolling_window))
        curr_rolling_std = None if step == 0 else float(np.std(rolling_window))
        curr_rolling_max = None if step == 0 else float(np.max(rolling_window))
        curr_lag_24h = req.lag_24h if step == 0 else float(rolling_window[0])

        X_step = build_single_feature_row(
            h,
            dow,
            req.month,
            curr_l1,
            curr_l2,
            curr_lag_24h,
            curr_rolling_mean,
            w["temp_c"],
            w["humidity_pct"],
            lag_3h=curr_l3,
            rolling_std=curr_rolling_std,
            rolling_max=curr_rolling_max,
        )

        # Predict all 3 quantiles and sort them to prevent "quantile crossing" (guarantees P10 <= P50 <= P90)
        p10_raw = float(ML_STATE["p10"].predict(X_step)[0])
        p50_raw = float(ML_STATE["p50"].predict(X_step)[0])
        p90_raw = float(ML_STATE["p90"].predict(X_step)[0])
        p10, p50, p90 = sorted([
            max(0.05, p10_raw),
            max(0.05, p50_raw),
            max(0.05, p90_raw)
        ])

        # Compute exact Shapley values (phi_i) for the immediate target hour (step == 0)
        if step == 0:
            X_first = X_step
            shap_vals = ML_STATE["shap_explainer"].shap_values(X_first)[0]
            base_val = float(ML_STATE["shap_explainer"].expected_value)

            # Pair feature names with their Shapley contributions and sort by largest absolute impact
            attributions = [
                ShapFeatureContribution(
                    feature=col,
                    shap_value_kwh=round(float(val), 4),
                    feature_value=round(float(X_first[col].iloc[0]), 3),
                )
                for col, val in zip(X_first.columns, shap_vals)
            ]
            attributions.sort(key=lambda x: abs(x.shap_value_kwh), reverse=True)

        forecast_points.append(
            HourlyQuantilePoint(
                hour=h,
                time_label=f"{h:02d}:00",
                p10=round(p10, 3),
                p50=round(p50, 3),
                p90=round(p90, 3),
                temp_c=w["temp_c"],
                humidity_pct=w["humidity_pct"],
                tariff_ghs_kwh=get_hourly_tou_tariff_ghs(h),
            )
        )

        # Advance autoregressive lags and 24-hour rolling window for the next step
        curr_l3, curr_l2, curr_l1 = curr_l2, curr_l1, p50
        rolling_window.append(p50)

    # Step 3: Billing & ESS Battery Arbitrage Optimization
    daily_kwh = sum(pt.p50 for pt in forecast_points)
    projected_monthly_kwh = round(daily_kwh * 30.0, 2)
    billing_summary = calculate_tiered_bill_ghs(projected_monthly_kwh, req.customer_class)

    battery_opt = optimize_24h_battery_dispatch(
        forecast_24h=[pt.model_dump() for pt in forecast_points],
        battery_capacity_kwh=req.battery_capacity_kwh,
        initial_soc_pct=req.initial_soc_pct,
        max_power_kw=req.max_power_kw,
    )

    latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    log_event(
        "INFO",
        "model.inference",
        f"POST /api/v1/forecast/24h | p50={forecast_points[0].p50} kWh | latency={latency_ms}ms",
    )

    return ForecastResponse(
        next_hour_p10=forecast_points[0].p10,
        next_hour_p50=forecast_points[0].p50,
        next_hour_p90=forecast_points[0].p90,
        projected_monthly_kwh=projected_monthly_kwh,
        billing_summary=billing_summary,
        model_metrics=ML_STATE["registry"]["metrics"],
        shap_base_value_kwh=round(base_val, 4),
        local_shap_attributions=attributions[:8],  # Top 8 drivers for clean UI chart
        forecast_24h=forecast_points,
        battery_optimization=battery_opt,
        inference_latency_ms=latency_ms,
    )


@app.get("/api/v1/telemetry/live")
def get_live_telemetry(window_minutes: int = 60, step_minutes: int = 15):
    """
    Powers the 'Live Telemetry' tab with a continuous rolling playback cursor:
      - Advances forward by `step_minutes` (default 15 mins) on every Refresh or Auto-15s poll.
      - Uses modular wrap-around indexing across the 1,440-minute buffer so active HVAC,
        Kitchen, and Laundry circuit spikes cycle dynamically in real time.
    """
    full_stream = ML_STATE["live_stream"]
    total_rows = len(full_stream)

    # Advance cursor smoothly through the 24-hour minute-by-minute recording
    current_offset = TELEMETRY_CURSOR["offset"]
    TELEMETRY_CURSOR["offset"] = (current_offset + step_minutes) % total_rows

    # Compute the sliding window [end_idx - window_minutes : end_idx] with wrap-around protection
    end_idx = window_minutes + current_offset
    if end_idx <= total_rows:
        df = full_stream.iloc[end_idx - window_minutes : end_idx]
    else:
        # Wrap cleanly from the end of the 24h buffer back to the beginning
        overflow = end_idx - total_rows
        df = pd.concat([full_stream.iloc[end_idx - window_minutes :], full_stream.iloc[:overflow]])

    latest = df.iloc[-1]

    ac_metrics = compute_ac_power_metrics(
        active_kw=float(latest["Global_active_power"]),
        reactive_kvar=float(latest["Global_reactive_power"]),
        voltage_v=float(latest["Voltage"]),
    )

    # Conservation of active power feeder breakdown (converting Wh/min to kW: * 60 / 1000)
    sub1_kw = float(latest["Sub_metering_1"]) * 60.0 / 1000.0
    sub2_kw = float(latest["Sub_metering_2"]) * 60.0 / 1000.0
    sub3_kw = float(latest["Sub_metering_3"]) * 60.0 / 1000.0
    unmetered_kw = max(0.0, float(latest["Global_active_power"]) - (sub1_kw + sub2_kw + sub3_kw))

    series = [
        {
            "time": idx.strftime("%H:%M:%S"),
            "active_kw": round(float(row["Global_active_power"]), 3),
            "reactive_kvar": round(float(row["Global_reactive_power"]), 3),
            "voltage_v": round(float(row["Voltage"]), 1),
        }
        for idx, row in df.iterrows()
    ]

    log_event(
        "INFO",
        "telemetry.stream",
        f"GET /api/v1/telemetry/live | ts={df.index[-1].strftime('%H:%M')} | active={ac_metrics['active_kw']} kW",
    )

    return {
        "latest_metrics": ac_metrics,
        "voltage_v": round(float(latest["Voltage"]), 1),
        "frequency_hz": 49.98,
        "feeders": [
            {"name": "Feeder 01 - HVAC & Water Heater", "kw": round(sub3_kw, 3)},
            {"name": "Feeder 02 - Kitchen Heavy Circuits", "kw": round(sub1_kw, 3)},
            {"name": "Feeder 03 - Laundry & Utility Motors", "kw": round(sub2_kw, 3)},
            {"name": "Feeder 04 - Lighting & Auxiliaries", "kw": round(unmetered_kw, 3)},
        ],
        "stream": series,
    }



@app.get("/api/v1/drift/audit")
def get_drift_audit():
    """
    Powers the 'Model Drift & SHAP' tab: runs KS-test + PSI comparing the most recent
    720 hours (30 days) against the training reference distribution.
    """
    recent_kwh = ML_STATE["feature_store"]["kwh"].iloc[-720:].tolist()
    audit = evaluate_data_drift(recent_kwh)

    log_event(
        "INFO",
        "drift.monitor",
        f"GET /api/v1/drift/audit | ks={audit['ks_statistic']} | status={audit['status']}"
    )

    return audit


@app.get("/api/v1/system/logs")
def get_system_logs():
    """Powers the 'System Logs' tab with live FastAPI & inference audit logs."""
    return {"logs": list(SYSTEM_LOGS)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
