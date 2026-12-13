from typing import List, Optional  # Type hints for structured lists and optional fields
from pydantic import BaseModel, Field  # Pydantic v2 base class and field validation constraints


class ForecastRequest(BaseModel):
    """
    Input contract sent by the frontend sidebar ('Telemetry Inputs') to request a forecast.
    Pydantic automatically rejects invalid types or out-of-range numbers with HTTP 422.
    """
    target_hour: int = Field(
        default=19, ge=0, le=23,
        description="Starting hour of the day (0 to 23)"
    )
    day_of_week: int = Field(
        default=2, ge=0, le=6,
        description="Day of week (0 = Monday, 6 = Sunday)"
    )
    month: int = Field(
        default=12, ge=1, le=12,
        description="Calendar month (1 to 12)"
    )
    lag_1h: float = Field(
        default=2.16, gt=0.0, le=50.0,
        description="Actual consumption 1 hour ago in kWh (must be > 0)"
    )
    lag_2h: float = Field(
        default=1.85, gt=0.0, le=50.0,
        description="Actual consumption 2 hours ago in kWh"
    )
    lag_24h: float = Field(
        default=2.05, gt=0.0, le=50.0,
        description="Actual consumption 24 hours ago in kWh"
    )
    rolling_mean_24h: float = Field(
        default=1.67, gt=0.0, le=50.0,
        description="24-hour rolling baseline average in kWh"
    )
    customer_class: str = Field(
        default="commercial",
        description="Tariff schedule: 'residential' or 'commercial'"
    )
    battery_capacity_kwh: float = Field(
        default=100.0, ge=0.0, le=5000.0,
        description="Total ESS battery capacity in kWh"
    )
    initial_soc_pct: float = Field(
        default=68.0, ge=15.0, le=95.0,
        description="Current battery State of Charge percentage (15% - 95%)"
    )
    max_power_kw: float = Field(
        default=35.0, gt=0.0, le=500.0,
        description="Maximum ESS inverter charge/discharge power in kW"
    )
    latitude: float = Field(
        default=5.30, ge=-90.0, le=90.0,
        description="Facility latitude (default: 5.30° N for Tarkwa, Ghana)"
    )
    longitude: float = Field(
        default=-1.99, ge=-180.0, le=180.0,
        description="Facility longitude (default: -1.99° W for Tarkwa, Ghana)"
    )


class HourlyQuantilePoint(BaseModel):
    """Represents a single hour's probabilistic demand prediction [P10, P50, P90]."""
    hour: int
    time_label: str
    p10: float
    p50: float
    p90: float
    temp_c: float
    humidity_pct: float
    tariff_ghs_kwh: float


class ShapFeatureContribution(BaseModel):
    """Represents one feature's additive Shapley contribution (phi_i) in kWh."""
    feature: str
    shap_value_kwh: float
    feature_value: float


class ForecastResponse(BaseModel):
    """
    Complete response payload powering the 'Quantile Forecast' AND 'Tariff & Arbitrage' tabs.
    """
    next_hour_p10: float
    next_hour_p50: float
    next_hour_p90: float
    projected_monthly_kwh: float
    billing_summary: dict
    model_metrics: dict
    shap_base_value_kwh: float
    local_shap_attributions: List[ShapFeatureContribution]
    forecast_24h: List[HourlyQuantilePoint]
    battery_optimization: dict
    inference_latency_ms: float
