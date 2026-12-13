// =============================================================================
// 1. EXPORTED TYPESCRIPT INTERFACES (Mirrors api/schemas.py)
// =============================================================================
export interface ForecastRequest {
  target_hour: number;
  day_of_week: number;
  month: number;
  lag_1h: number;
  lag_2h: number;
  lag_24h: number;
  rolling_mean_24h: number;
  customer_class: "residential" | "commercial";
  battery_capacity_kwh: number;
  initial_soc_pct: number;
  max_power_kw?: number;
  latitude: number;
  longitude: number;
}

export interface HourlyQuantilePoint {
  hour: number;
  time_label: string;
  p10: number;
  p50: number;
  p90: number;
  band_range?: [number, number];
  temp_c: number;
  humidity_pct: number;
  tariff_ghs_kwh: number;
}

export interface ShapAttribution {
  feature: string;
  shap_value_kwh: number;
  feature_value: number;
}

export interface BatteryScheduleRow {
  hour: string;
  tariff_ghs_kwh: number;
  p50_demand_kwh: number;
  p90_ceiling_kwh: number;
  battery_power_kw: number;
  soc_pct: number;
  mode: string;
  hourly_savings_ghs: number;
}

export interface ForecastResponse {
  next_hour_p10: number;
  next_hour_p50: number;
  next_hour_p90: number;
  projected_monthly_kwh: number;
  billing_summary: {
    monthly_kwh: number;
    estimated_cost_ghs: number;
    tariff_band: string;
  };
  model_metrics: {
    p10_pinball_loss: number;
    p50_pinball_loss: number;
    p50_mae: number;
    p50_rmse: number;
    p50_r2: number;
    p90_pinball_loss: number;
    interval_coverage_80pct: number;
  };
  shap_base_value_kwh: number;
  local_shap_attributions: ShapAttribution[];
  forecast_24h: HourlyQuantilePoint[];
  battery_optimization: {
    daily_baseline_cost_ghs: number;
    daily_optimized_cost_ghs: number;
    projected_daily_savings_ghs: number;
    projected_monthly_savings_ghs: number;
    final_soc_pct: number;
    hourly_schedule: BatteryScheduleRow[];
  };
  inference_latency_ms: number;
}

export interface TelemetryResponse {
  latest_metrics: {
    active_kw: number;
    reactive_kvar: number;
    apparent_kva: number;
    power_factor: number;
    phase_angle_deg: number;
    voltage_status: string;
  };
  voltage_v: number;
  frequency_hz: number;
  feeders: { name: string; kw: number }[];
  stream: { time: string; active_kw: number; reactive_kvar: number; voltage_v: number }[];
}

export interface DriftAuditResponse {
  ks_statistic: number;
  ks_p_value: number;
  ks_threshold: number;
  psi_score: number;
  psi_status: string;
  baseline_mean_kwh: number;
  live_mean_kwh: number;
  mean_shift_kwh: number;
  drift_detected: boolean;
  status: string;
}

// =============================================================================
// 2. TYPED API CLIENT FUNCTIONS (Talks to FastAPI on Port 8000)
// =============================================================================
const API_ROOT = (process.env.NEXT_PUBLIC_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
const API_BASE = `${API_ROOT}/api/v1`;

export async function fetch24hForecast(payload: ForecastRequest): Promise<ForecastResponse> {
  const res = await fetch(`${API_BASE}/forecast/24h`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (!res.ok) {
    throw new Error(`Forecast API error: HTTP ${res.status}`);
  }

  const raw: ForecastResponse = await res.json();
  const series = Array.isArray(raw?.forecast_24h) ? raw.forecast_24h : [];

  return {
    ...raw,
    forecast_24h: series.map((pt) => ({
      ...pt,
      band_range: [pt.p10, pt.p90],
    })),
  };
}

export async function fetchLiveTelemetry(windowMinutes = 60): Promise<TelemetryResponse> {
  const res = await fetch(`${API_BASE}/telemetry/live?window_minutes=${windowMinutes}`);
  if (!res.ok) throw new Error(`Telemetry API error: HTTP ${res.status}`);
  return res.json();
}

export async function fetchDriftAudit(): Promise<DriftAuditResponse> {
  const res = await fetch(`${API_BASE}/drift/audit`);
  if (!res.ok) throw new Error(`Drift API error: HTTP ${res.status}`);
  return res.json();
}

export async function fetchSystemLogs(): Promise<{ logs: string[] }> {
  const res = await fetch(`${API_BASE}/system/logs`);
  if (!res.ok) throw new Error(`Logs API error: HTTP ${res.status}`);
  return res.json();
}
