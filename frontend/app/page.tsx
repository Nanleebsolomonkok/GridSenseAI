
"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Activity, BarChart3, BatteryCharging, Cpu, Play, RefreshCw,
  ShieldCheck, Terminal, Zap, AlertTriangle, Wifi,
} from "lucide-react";
import {
  Area, Bar, BarChart, CartesianGrid, Cell, ComposedChart, Line,
  ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import {
  fetch24hForecast,
  fetchDriftAudit,
  fetchLiveTelemetry,
  fetchSystemLogs,
} from "@/lib/apiClient";
import type {
  BatteryScheduleRow,
  DriftAuditResponse,
  ForecastRequest,
  ForecastResponse,
  HourlyQuantilePoint,
  TelemetryResponse,
} from "@/lib/apiClient";

type TabId = "telemetry" | "quantile" | "arbitrage" | "drift" | "logs";
type NumericForecastKey = Exclude<keyof ForecastRequest, "customer_class">;
const DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
const tabs: { id: TabId; label: string; icon: typeof Activity }[] = [
  { id: "telemetry", label: "Live Telemetry", icon: Activity },
  { id: "quantile", label: "Quantile Forecast", icon: BarChart3 },
  { id: "arbitrage", label: "Tariff & Battery Arbitrage", icon: BatteryCharging },
  { id: "drift", label: "Model Drift & SHAP", icon: Cpu },
  { id: "logs", label: "System Logs", icon: Terminal },
];

const initialParams: ForecastRequest = {
  target_hour: 19, day_of_week: 2, month: 12, lag_1h: 2.16, lag_2h: 1.85,
  lag_24h: 2.05, rolling_mean_24h: 1.67, customer_class: "commercial",
  battery_capacity_kwh: 100, initial_soc_pct: 68, max_power_kw: 35,
  latitude: 5.3, longitude: -1.99,
};

const NUMERIC_BOUNDS: Partial<Record<NumericForecastKey, { min: number; max: number; message: string }>> = {
  lag_1h: { min: 0.01, max: 50, message: "Must be > 0 and ≤ 50 kWh" },
  lag_2h: { min: 0.01, max: 50, message: "Must be > 0 and ≤ 50 kWh" },
  lag_24h: { min: 0.01, max: 50, message: "Must be > 0 and ≤ 50 kWh" },
  rolling_mean_24h: { min: 0.01, max: 50, message: "Must be > 0 and ≤ 50 kWh" },
  battery_capacity_kwh: { min: 0, max: 5000, message: "Must be 0 to 5000 kWh" },
  max_power_kw: { min: 1, max: 500, message: "Must be 1 to 500 kW" },
};

function makeDemoData(): { forecast: ForecastResponse; telemetry: TelemetryResponse; drift: DriftAuditResponse; logs: string[] } {
  const hourly: HourlyQuantilePoint[] = Array.from({ length: 24 }, (_, hour) => {
    const base = 1.35 + 0.48 * Math.sin(((hour - 7) / 24) * Math.PI * 2) + (hour >= 18 && hour <= 22 ? 0.9 : 0);
    const p10 = Number((base * 0.82).toFixed(2));
    const p50 = Number(base.toFixed(2));
    const p90 = Number((base * 1.2).toFixed(2));
    return {
      hour,
      time_label: `${String(hour).padStart(2, "0")}:00`,
      p10,
      p50,
      p90,
      band_range: [p10, p90],
      temp_c: 28.5,
      humidity_pct: 74,
      tariff_ghs_kwh: hour >= 18 && hour <= 22 ? 1.9 : 0.85,
    };
  });
  const schedule: BatteryScheduleRow[] = hourly.map((pt) => {
    const discharge = pt.hour >= 18 && pt.hour <= 21;
    const charge = pt.hour >= 1 && pt.hour <= 4;
    const power = discharge ? 12 : charge ? -8 : 0;
    return {
      hour: pt.time_label,
      tariff_ghs_kwh: pt.tariff_ghs_kwh,
      p50_demand_kwh: pt.p50,
      p90_ceiling_kwh: pt.p90,
      battery_power_kw: power,
      soc_pct: Math.max(20, Math.min(95, 68 + (charge ? pt.hour * 3 : discharge ? -(pt.hour - 17) * 8 : 0))),
      mode: discharge ? "Discharge" : charge ? "Charge" : "Standby",
      hourly_savings_ghs: discharge ? 2.8 : 0,
    };
  });
  const stream = Array.from({ length: 12 }, (_, i) => ({
    time: `${String(i * 2).padStart(2, "0")}:00:00`,
    active_kw: Number((80 + Math.sin(i * 0.8) * 14 + (i > 8 ? 12 : 0)).toFixed(1)),
    reactive_kvar: Number((22 + Math.cos(i * 0.7) * 5).toFixed(1)),
    voltage_v: 230.4,
  }));
  return {
    forecast: {
      inference_latency_ms: 42, next_hour_p10: 1.72, next_hour_p50: 2.1, next_hour_p90: 2.54,
      projected_monthly_kwh: 1512, shap_base_value_kwh: 1.84, forecast_24h: hourly,
      local_shap_attributions: [
        { feature: "Lag 1 hour", shap_value_kwh: 0.31, feature_value: 2.16 },
        { feature: "24h rolling mean", shap_value_kwh: 0.22, feature_value: 1.67 },
        { feature: "Hour of day", shap_value_kwh: 0.16, feature_value: 19 },
        { feature: "Lag 24 hours", shap_value_kwh: -0.12, feature_value: 2.05 },
        { feature: "Day of week", shap_value_kwh: -0.07, feature_value: 2 },
      ],
      model_metrics: {
        p10_pinball_loss: 0.08, p50_pinball_loss: 0.11, p50_mae: 0.18, p50_rmse: 0.24,
        p50_r2: 0.91, p90_pinball_loss: 0.09, interval_coverage_80pct: 0.82,
      },
      billing_summary: { monthly_kwh: 1512, estimated_cost_ghs: 2872.8, tariff_band: "Commercial Tier 2" },
      battery_optimization: {
        daily_baseline_cost_ghs: 52.4, daily_optimized_cost_ghs: 41.2,
        projected_daily_savings_ghs: 11.2, projected_monthly_savings_ghs: 336,
        final_soc_pct: 68, hourly_schedule: schedule,
      },
    },
    telemetry: {
      latest_metrics: {
        active_kw: 96.4, reactive_kvar: 27.2, apparent_kva: 100.1,
        power_factor: 0.963, phase_angle_deg: 15.6, voltage_status: "Nominal",
      },
      frequency_hz: 50.01, voltage_v: 230.4,
      feeders: [
        { name: "Feeder 01 - HVAC & Water Heater", kw: 42.1 },
        { name: "Feeder 02 - Kitchen Heavy Circuits", kw: 24.8 },
        { name: "Feeder 03 - Laundry & Utility Motors", kw: 16.5 },
        { name: "Feeder 04 - Lighting & Auxiliaries", kw: 13.0 },
      ],
      stream,
    },
    drift: {
      status: "Nominal", drift_detected: false, ks_statistic: 0.08, ks_threshold: 0.2,
      ks_p_value: 0.74, psi_score: 0.06, psi_status: "Stable", mean_shift_kwh: 0.04,
      baseline_mean_kwh: 1.82, live_mean_kwh: 1.86,
    },
    logs: [
      "[INFO] GridSense API initialised", "[INFO] Loaded quantile gradient boosting model v3.1",
      "[INFO] Telemetry stream connected: Tarkwa-Substation-04", "[INFO] Forecast inference completed in 42 ms",
      "[INFO] Drift audit passed: KS statistic below threshold", "[INFO] Battery dispatch schedule optimised",
    ],
  };
}

function Panel({ title, subtitle, children, className = "" }: { title: string; subtitle?: string; children: React.ReactNode; className?: string }) {
  return <section className={`panel ${className}`}><div className="panel-heading"><div><h2>{title}</h2>{subtitle && <p>{subtitle}</p>}</div></div>{children}</section>;
}
function Kpi({ label, value, detail, icon: Icon }: { label: string; value: string; detail?: string; icon: typeof Activity }) {
  return <div className="kpi"><div className="kpi-top"><span>{label}</span><Icon size={17} /></div><strong>{value}</strong>{detail && <small>{detail}</small>}</div>;
}
function money(value: number) { return `GHS ${value.toLocaleString("en-GH", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`; }
function ForecastTooltip({ active, payload }: { active?: boolean; payload?: Array<{ payload?: HourlyQuantilePoint }> }) {
  const pt = active ? payload?.[0]?.payload : undefined;
  if (!pt) return null;
  return (
    <div style={{ background: "#111a2a", border: "1px solid #29364b", borderRadius: 10, color: "#e5edf7", padding: "10px 12px", fontSize: 11, lineHeight: 1.6 }}>
      <div style={{ fontWeight: 700, marginBottom: 4 }}>{pt.time_label} · GHS {pt.tariff_ghs_kwh.toFixed(2)}/kWh</div>
      <div style={{ color: "#6ee7b7" }}>P50 median: {pt.p50.toFixed(2)} kWh</div>
      <div style={{ color: "#94a3b8" }}>80% band: {pt.p10.toFixed(2)} – {pt.p90.toFixed(2)} kWh</div>
      <div style={{ color: "#7dd3fc" }}>Weather: {pt.temp_c.toFixed(1)}°C · {pt.humidity_pct.toFixed(0)}% RH</div>
    </div>
  );
}

export default function GridSenseDashboard() {
  const [activeTab, setActiveTab] = useState<TabId>("quantile");
  const [params, setParams] = useState<ForecastRequest>(initialParams);
  const [drafts, setDrafts] = useState<Partial<Record<NumericForecastKey, string>>>({});
  const [fieldErrors, setFieldErrors] = useState<Partial<Record<NumericForecastKey, string>>>({});
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryResponse | null>(null);
  const [drift, setDrift] = useState<DriftAuditResponse | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [loadingForecast, setLoadingForecast] = useState(false);
  const [loadingMonitoring, setLoadingMonitoring] = useState(false);
  const [autoRefreshTelemetry, setAutoRefreshTelemetry] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [demoMode, setDemoMode] = useState(false);
  const hasValidationErrors = Object.values(fieldErrors).some(Boolean);
  const loading = loadingForecast || loadingMonitoring;

  const runForecastPipeline = useCallback(async () => {
    setLoadingForecast(true);
    try {
      const nextForecast = await fetch24hForecast(params);
      setForecast(nextForecast);
      setError(null);
      setDemoMode(false);
    } catch {
      const demo = makeDemoData();
      setForecast(demo.forecast);
      setDemoMode(true);
      setError("FastAPI forecast endpoint could not be reached. Demo data is shown; check your API URL and backend status.");
    } finally {
      setLoadingForecast(false);
    }
  }, [params]);

  const refreshMonitoring = useCallback(async (targets: { telemetry?: boolean; drift?: boolean; logs?: boolean } = { telemetry: true, drift: true, logs: true }) => {
    setLoadingMonitoring(true);
    try {
      const demo = makeDemoData();
      let anyFailed = false;
      if (targets.telemetry) {
        try { setTelemetry(await fetchLiveTelemetry(60)); }
        catch { setTelemetry((prev) => prev ?? demo.telemetry); anyFailed = true; }
      }
      if (targets.drift) {
        try { setDrift(await fetchDriftAudit()); }
        catch { setDrift((prev) => prev ?? demo.drift); anyFailed = true; }
      }
      if (targets.logs) {
        try { setLogs((await fetchSystemLogs()).logs); }
        catch { setLogs((prev) => (prev.length ? prev : demo.logs)); anyFailed = true; }
      }
      if (anyFailed) {
        setDemoMode(true);
        setError("One or more FastAPI monitoring endpoints could not be reached. Demo data is shown for unavailable services.");
      } else {
        setError(null);
        setDemoMode(false);
      }
    } finally {
      setLoadingMonitoring(false);
    }
  }, []);

  useEffect(() => {
    if (hasValidationErrors) return;
    const debounceTimer = setTimeout(() => {
      void runForecastPipeline();
    }, 300);

    return () => clearTimeout(debounceTimer);
  }, [hasValidationErrors, runForecastPipeline]);

  useEffect(() => {
    void refreshMonitoring({ telemetry: true, drift: true, logs: true });
  }, [refreshMonitoring]);

  useEffect(() => {
    if (!autoRefreshTelemetry || activeTab !== "telemetry") return;
    const interval = setInterval(() => {
      void refreshMonitoring({ telemetry: true, logs: true });
    }, 15000);
    return () => clearInterval(interval);
  }, [activeTab, autoRefreshTelemetry, refreshMonitoring]);

  const retryAll = () => {
    if (!hasValidationErrors) void runForecastPipeline();
    void refreshMonitoring({ telemetry: true, drift: true, logs: true });
  };

  const updateNumber = (key: NumericForecastKey, value: number) => setParams((current) => ({ ...current, [key]: value }));
  const handleNumericInput = (key: NumericForecastKey, rawValue: string) => {
    setDrafts((current) => ({ ...current, [key]: rawValue }));
    const parsed = Number(rawValue);
    const bounds = NUMERIC_BOUNDS[key];
    if (rawValue.trim() === "" || !Number.isFinite(parsed) || (bounds && (parsed < bounds.min || parsed > bounds.max))) {
      setFieldErrors((current) => ({ ...current, [key]: bounds?.message ?? "Enter a valid number" }));
      return;
    }
    setFieldErrors((current) => {
      const next = { ...current };
      delete next[key];
      return next;
    });
    updateNumber(key, parsed);
  };
  const getInputValue = (key: NumericForecastKey) => drafts[key] ?? String(params[key] ?? "");
  const chartTooltip = { contentStyle: { background: "#111a2a", border: "1px solid #29364b", borderRadius: 10, color: "#e5edf7" } };

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand-wrap"><div className="brand"><Zap size={21} fill="currentColor" /> <span>GridSense AI</span></div><span className="station-tag">ECG-Western-Grid / Tarkwa-Substation-04</span></div>
        <div className="status-wrap"><span className={`status-pill ${demoMode ? "warning" : "good"}`}><span className="status-dot" />API: {forecast ? `${forecast.inference_latency_ms}ms` : "Connecting..."}</span><span className="status-pill">v3.1-Quantile</span><span className="status-pill good">Drift: {drift?.status ?? "Checking"}</span><span className="location">Tarkwa Nsuaem, GH</span></div>
      </header>

      <nav className="tabs" aria-label="Dashboard sections">{tabs.map(({ id, label, icon: Icon }) => <button key={id} onClick={() => setActiveTab(id)} className={activeTab === id ? "tab active" : "tab"}><Icon size={16} />{label}</button>)}</nav>

      {error && <div className="notice"><AlertTriangle size={17} /><span>{error}</span><button onClick={retryAll}>Retry</button></div>}
      {demoMode && <div className="demo-label">DEMO DATA — connect your FastAPI backend to display live results.</div>}

      <div className="workspace">
        <aside className="sidebar">
          <div className="sidebar-title"><span>Telemetry Inputs</span><span className="muted-mini">MODEL INPUTS</span></div>
          <div className="field"><label htmlFor="target-hour">Target Hour <b>{String(params.target_hour).padStart(2, "0")}:00</b></label><input id="target-hour" type="range" min="0" max="23" value={params.target_hour} onChange={(e) => updateNumber("target_hour", Number(e.target.value))} /></div>
          <div className="field"><label htmlFor="day">Day of Week</label><select id="day" value={params.day_of_week} onChange={(e) => updateNumber("day_of_week", Number(e.target.value))}>{DAYS.map((day, index) => <option value={index} key={day}>{day}</option>)}</select></div>
          <div className="field-group"><p className="group-label">Meter State (kWh)</p>{([ ["lag_1h", "Lag 1h (Current)"], ["lag_2h", "Lag 2h"], ["lag_24h", "Lag 24h (Yesterday)"], ["rolling_mean_24h", "24h Rolling Mean"] ] as const).map(([key, label]) => <div className="field" key={key}><label htmlFor={key}>{label}</label><input id={key} type="number" min="0.01" max="50" step="0.05" className={fieldErrors[key] ? "input-invalid" : undefined} value={getInputValue(key)} onChange={(e) => handleNumericInput(key, e.target.value)} />{fieldErrors[key] && <span className="field-error">{fieldErrors[key]}</span>}</div>)}</div>
          <div className="field-group"><p className="group-label">Tariff & Battery</p><div className="field"><label htmlFor="tariff">Tariff Schema</label><select id="tariff" value={params.customer_class} onChange={(e) => setParams((current) => ({ ...current, customer_class: e.target.value as ForecastRequest["customer_class"] }))}><option value="commercial">PURC Commercial Tier 2 (GHS)</option><option value="residential">ECG Residential Progressive (GHS)</option></select></div><div className="field"><label htmlFor="soc">ESS Battery SoC <b>{params.initial_soc_pct}%</b></label><input id="soc" type="range" min="15" max="95" value={params.initial_soc_pct} onChange={(e) => updateNumber("initial_soc_pct", Number(e.target.value))} /></div><div className="field"><label htmlFor="capacity">Battery Capacity (kWh)</label><input id="capacity" type="number" min="0" max="5000" className={fieldErrors.battery_capacity_kwh ? "input-invalid" : undefined} value={getInputValue("battery_capacity_kwh")} onChange={(e) => handleNumericInput("battery_capacity_kwh", e.target.value)} />{fieldErrors.battery_capacity_kwh && <span className="field-error">{fieldErrors.battery_capacity_kwh}</span>}</div><div className="field"><label htmlFor="max-power">Max Inverter Power (kW)</label><input id="max-power" type="number" min="1" max="500" className={fieldErrors.max_power_kw ? "input-invalid" : undefined} value={getInputValue("max_power_kw")} onChange={(e) => handleNumericInput("max_power_kw", e.target.value)} />{fieldErrors.max_power_kw && <span className="field-error">{fieldErrors.max_power_kw}</span>}</div></div>
          <button className="run-button" onClick={() => void runForecastPipeline()} disabled={loadingForecast || hasValidationErrors}><Play size={16} fill="currentColor" />{loadingForecast ? "Running Inference..." : "Run Inference Pipeline"}</button>
          <p className="sidebar-foot"><ShieldCheck size={14} /> {hasValidationErrors ? "Fix highlighted input bounds to run inference." : "Inputs are sent to the configured FastAPI service."}</p>
        </aside>

        <section className="main-content">
          {loading && !forecast ? <div className="loading-state"><RefreshCw className="spin" /> Loading GridSense data...</div> : null}

          {activeTab === "quantile" && forecast && <>
            <div className="page-heading"><div><p className="eyebrow">DEMAND INTELLIGENCE</p><h1>Quantile Forecast</h1><p>Probabilistic load prediction and model explainability.</p></div><span className="live-chip"><span className="status-dot" /> Forecast ready</span></div>
            <div className="kpi-grid">
              <Kpi label="t+1h P50 Median Forecast" value={`${forecast.next_hour_p50.toFixed(2)} kWh`} detail={`Floor P10: ${forecast.next_hour_p10.toFixed(2)} kWh`} icon={Activity} />
              <Kpi label="P90 Peak Ceiling" value={`${forecast.next_hour_p90.toFixed(2)} kWh`} detail={`80% coverage: ${(forecast.model_metrics.interval_coverage_80pct * 100).toFixed(1)}%`} icon={BarChart3} />
              <Kpi label="Projected Monthly Cost" value={money(forecast.billing_summary.estimated_cost_ghs)} detail={`${forecast.projected_monthly_kwh.toLocaleString()} kWh · ${forecast.billing_summary.tariff_band}`} icon={Zap} />
              <Kpi label="Model Accuracy" value={`R² ${forecast.model_metrics.p50_r2.toFixed(3)}`} detail={`MAE ${forecast.model_metrics.p50_mae.toFixed(2)} · RMSE ${forecast.model_metrics.p50_rmse.toFixed(2)} kWh · P90 loss ${forecast.model_metrics.p90_pinball_loss.toFixed(3)}`} icon={ShieldCheck} />
            </div>
            <Panel title="24-Hour Probabilistic Demand Forecast" subtitle="Quantile Gradient Boosted Trees · P10–P50–P90 prediction interval & weather context">
              <div className="chart-area"><ResponsiveContainer width="100%" height="100%"><ComposedChart data={forecast.forecast_24h} margin={{ top: 12, right: 18, left: 0, bottom: 4 }}><CartesianGrid stroke="#263247" strokeDasharray="3 3" vertical={false} /><XAxis dataKey="time_label" tick={{ fill: "#8290a6", fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis tick={{ fill: "#8290a6", fontSize: 11 }} axisLine={false} tickLine={false} /><Tooltip content={<ForecastTooltip />} /><Area dataKey="band_range" stroke="none" fill="#10b981" fillOpacity={0.18} name="P10–P90 interval" /><Line type="monotone" dataKey="p50" stroke="#10b981" strokeWidth={2.5} dot={{ r: 2, fill: "#10b981" }} name="P50 median (kWh)" /><ReferenceLine y={params.rolling_mean_24h} stroke="#f59e0b" strokeDasharray="5 5" label={{ value: "24h baseline", fill: "#f59e0b", fontSize: 10 }} /></ComposedChart></ResponsiveContainer></div>
            </Panel>
            <div className="two-column">
              <Panel title="SHAP Feature Attribution" subtitle={`Impact relative to base expectation (${forecast.shap_base_value_kwh.toFixed(2)} kWh)`}><div className="chart-area short"><ResponsiveContainer width="100%" height="100%"><BarChart data={forecast.local_shap_attributions} layout="vertical" margin={{ top: 5, right: 18, left: 28, bottom: 5 }}><CartesianGrid stroke="#263247" strokeDasharray="3 3" horizontal={false} /><XAxis type="number" tick={{ fill: "#8290a6", fontSize: 10 }} axisLine={false} /><YAxis type="category" dataKey="feature" width={112} tick={{ fill: "#aab6c8", fontSize: 10 }} axisLine={false} tickLine={false} /><Tooltip {...chartTooltip} /><ReferenceLine x={0} stroke="#64748b" /><Bar dataKey="shap_value_kwh" name="SHAP impact (kWh)" radius={[0, 4, 4, 0]}>{forecast.local_shap_attributions.map((item, index) => <Cell key={`${item.feature}-${index}`} fill={item.shap_value_kwh >= 0 ? "#10b981" : "#38bdf8"} />)}</Bar></BarChart></ResponsiveContainer></div></Panel>
              <Panel title="ESS Dispatch Summary" subtitle="Battery actions selected for load shifting"><div className="table-wrap"><table><thead><tr><th>Window</th><th>Action</th><th>Power</th><th>SoC</th><th>Savings</th></tr></thead><tbody>{forecast.battery_optimization.hourly_schedule.filter((row) => row.battery_power_kw !== 0).slice(0, 7).map((row) => <tr key={row.hour}><td>{row.hour}</td><td><span className={row.battery_power_kw > 0 ? "text-green" : "text-blue"}>{row.mode}</span></td><td>{row.battery_power_kw > 0 ? "+" : ""}{row.battery_power_kw} kW</td><td>{row.soc_pct}%</td><td>{money(row.hourly_savings_ghs)}</td></tr>)}</tbody></table></div><div className="savings-total"><span>Projected Monthly Arbitrage Savings</span><strong>{money(forecast.battery_optimization.projected_monthly_savings_ghs)}</strong></div></Panel>
            </div>
          </>}

          {activeTab === "telemetry" && telemetry && <>
            <div className="page-heading">
              <div><p className="eyebrow">SUBSTATION MONITORING</p><h1>Live Telemetry</h1><p>Electrical operating conditions, feeder load distribution, and recent power stream.</p></div>
              <div className="heading-actions">
                <span className={`live-chip ${telemetry.latest_metrics.voltage_status.toLowerCase() === "nominal" ? "" : "warning"}`}><span className="status-dot" /> Voltage: {telemetry.latest_metrics.voltage_status}</span>
                <button className={`secondary-button ${autoRefreshTelemetry ? "active" : ""}`} onClick={() => setAutoRefreshTelemetry((prev) => !prev)}><Wifi size={14} /> {autoRefreshTelemetry ? "Auto 15s: On" : "Auto 15s: Off"}</button>
                <button className="secondary-button" onClick={() => void refreshMonitoring({ telemetry: true, logs: true })} disabled={loadingMonitoring}><RefreshCw size={14} className={loadingMonitoring ? "spin" : undefined} /> Refresh</button>
              </div>
            </div>
            <div className="kpi-grid"><Kpi label="Active Load (P)" value={`${telemetry.latest_metrics.active_kw.toFixed(1)} kW`} detail={`Apparent: ${telemetry.latest_metrics.apparent_kva.toFixed(1)} kVA · Q: ${telemetry.latest_metrics.reactive_kvar.toFixed(1)} kVAR`} icon={Activity} /><Kpi label="Grid Frequency" value={`${telemetry.frequency_hz.toFixed(2)} Hz`} detail="Nominal reference: 50 Hz" icon={Wifi} /><Kpi label="Line Voltage" value={`${telemetry.voltage_v.toFixed(1)} V`} detail={`Status: ${telemetry.latest_metrics.voltage_status} (230V nominal)`} icon={Zap} /><Kpi label="Power Factor" value={telemetry.latest_metrics.power_factor.toFixed(3)} detail={`cos φ · Phase angle ${telemetry.latest_metrics.phase_angle_deg.toFixed(1)}°`} icon={ShieldCheck} /></div>
            <Panel title="Substation Active & Reactive Power Stream" subtitle="Recent telemetry samples returned by the FastAPI service"><div className="chart-area"><ResponsiveContainer width="100%" height="100%"><ComposedChart data={telemetry.stream}><CartesianGrid stroke="#263247" strokeDasharray="3 3" vertical={false} /><XAxis dataKey="time" tick={{ fill: "#8290a6", fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis tick={{ fill: "#8290a6", fontSize: 11 }} axisLine={false} tickLine={false} /><Tooltip {...chartTooltip} /><Bar dataKey="active_kw" fill="#10b981" radius={[4, 4, 0, 0]} name="Active power (kW)" /><Line dataKey="reactive_kvar" stroke="#38bdf8" strokeWidth={2} dot={false} name="Reactive power (kVAR)" /></ComposedChart></ResponsiveContainer></div></Panel>
            <Panel title="4-Feeder Circuit Breakdown" subtitle="Conservation of active power across substation circuits">
              <div className="metric-list feeder-list">
                {(() => {
                  const totalFeederKw = Math.max(telemetry.feeders.reduce((sum, f) => sum + f.kw, 0), 0.001);
                  return telemetry.feeders.map((feeder) => {
                    const pct = Math.min(100, (feeder.kw / totalFeederKw) * 100);
                    return <div key={feeder.name}><span>{feeder.name}</span><div className="meter"><i style={{ width: `${pct}%` }} /></div><b>{feeder.kw.toFixed(2)} kW ({pct.toFixed(0)}%)</b></div>;
                  });
                })()}
              </div>
            </Panel>
          </>}

          {activeTab === "arbitrage" && forecast && <>
            <div className="page-heading"><div><p className="eyebrow">ENERGY STORAGE OPTIMISATION</p><h1>Tariff & Battery Arbitrage</h1><p>Daily charge and discharge schedule for the energy storage system.</p></div></div>
            <div className="kpi-grid"><Kpi label="Daily Net Savings" value={money(forecast.battery_optimization.projected_daily_savings_ghs)} detail={`Baseline ${money(forecast.battery_optimization.daily_baseline_cost_ghs)} → Optimized ${money(forecast.battery_optimization.daily_optimized_cost_ghs)}`} icon={Zap} /><Kpi label="Monthly Savings" value={money(forecast.battery_optimization.projected_monthly_savings_ghs)} detail="Projected arbitrage value (30d)" icon={BatteryCharging} /><Kpi label="Battery Capacity" value={`${params.battery_capacity_kwh} kWh`} detail={`SoC ${params.initial_soc_pct}% → ${forecast.battery_optimization.final_soc_pct}% · Max ${params.max_power_kw ?? 35} kW`} icon={Activity} /><Kpi label="Tariff Class" value={params.customer_class === "commercial" ? "Commercial" : "Residential"} detail={forecast.billing_summary.tariff_band} icon={ShieldCheck} /></div>
            <Panel title="24-Hour Tariff & Battery Dispatch" subtitle="Positive bars = peak discharge · Negative bars = off-peak charge"><div className="chart-area"><ResponsiveContainer width="100%" height="100%"><ComposedChart data={forecast.battery_optimization.hourly_schedule}><CartesianGrid stroke="#263247" strokeDasharray="3 3" vertical={false} /><XAxis dataKey="hour" tick={{ fill: "#8290a6", fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis yAxisId="power" tick={{ fill: "#8290a6", fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis yAxisId="tariff" orientation="right" tick={{ fill: "#8290a6", fontSize: 11 }} axisLine={false} tickLine={false} /><Tooltip {...chartTooltip} /><ReferenceLine yAxisId="power" y={0} stroke="#64748b" /><Bar yAxisId="power" dataKey="battery_power_kw" name="Battery power (kW)" radius={[4, 4, 0, 0]}>{forecast.battery_optimization.hourly_schedule.map((entry, index) => <Cell key={`${entry.hour}-${index}`} fill={entry.battery_power_kw > 0 ? "#10b981" : entry.battery_power_kw < 0 ? "#3b82f6" : "#475569"} />)}</Bar><Line yAxisId="tariff" dataKey="tariff_ghs_kwh" stroke="#f59e0b" strokeWidth={2} dot={false} name="Tariff (GHS/kWh)" /></ComposedChart></ResponsiveContainer></div></Panel>
            <Panel title="Hourly Dispatch Schedule"><div className="table-wrap"><table><thead><tr><th>Hour</th><th>Mode</th><th>P50 / P90 (kWh)</th><th>Power (kW)</th><th>State of Charge</th><th>Hourly Savings</th></tr></thead><tbody>{forecast.battery_optimization.hourly_schedule.map((row) => <tr key={row.hour}><td>{row.hour}</td><td>{row.mode}</td><td>{row.p50_demand_kwh.toFixed(2)} / {row.p90_ceiling_kwh.toFixed(2)}</td><td>{row.battery_power_kw > 0 ? "+" : ""}{row.battery_power_kw}</td><td>{row.soc_pct}%</td><td>{money(row.hourly_savings_ghs)}</td></tr>)}</tbody></table></div></Panel>
          </>}

          {activeTab === "drift" && drift && <>
            <div className="page-heading"><div><p className="eyebrow">MACHINE LEARNING OPERATIONS</p><h1>Model Drift & SHAP</h1><p>Monitor input distribution changes and model stability.</p></div><span className={`live-chip ${drift.status.toLowerCase() === "nominal" ? "" : "warning"}`}>{drift.status}</span></div>
            <div className="kpi-grid"><Kpi label="Kolmogorov–Smirnov Statistic" value={drift.ks_statistic.toFixed(3)} detail={`Alert threshold: ${drift.ks_threshold} · p-value: ${drift.ks_p_value}`} icon={Activity} /><Kpi label="Population Stability Index" value={drift.psi_score.toFixed(3)} detail={`Status: ${drift.psi_status}`} icon={BarChart3} /><Kpi label="Distribution Mean Shift" value={`${drift.mean_shift_kwh >= 0 ? "+" : ""}${drift.mean_shift_kwh.toFixed(3)} kWh`} detail={`Baseline ${drift.baseline_mean_kwh} · Live ${drift.live_mean_kwh}`} icon={Cpu} /><Kpi label="Model Health" value={drift.status} detail="Latest drift audit result" icon={ShieldCheck} /></div>
            <Panel title="Drift Audit Interpretation" subtitle="Compare the latest distribution statistics with configured thresholds"><div className="metric-list"><div><span>KS statistic</span><div className="meter"><i style={{ width: `${Math.min(100, drift.ks_statistic / Math.max(drift.ks_threshold, 0.001) * 100)}%` }} /></div><b>{drift.ks_statistic.toFixed(3)} / {drift.ks_threshold}</b></div><div><span>PSI score</span><div className="meter blue-meter"><i style={{ width: `${Math.min(100, drift.psi_score * 100)}%` }} /></div><b>{drift.psi_score.toFixed(3)}</b></div></div></Panel>
          </>}

          {activeTab === "logs" && <>
            <div className="page-heading"><div><p className="eyebrow">SYSTEM OBSERVABILITY</p><h1>System Logs</h1><p>FastAPI, telemetry and inference audit messages.</p></div><button className="secondary-button" onClick={() => void refreshMonitoring({ logs: true })} disabled={loadingMonitoring}><RefreshCw size={15} className={loadingMonitoring ? "spin" : undefined} /> Refresh logs</button></div>
            <Panel title="Live FastAPI & Inference Audit Stream" subtitle={`${logs.length} messages returned by the service`}><div className="log-list">{logs.map((line, index) => <div className="log-line" key={`${index}-${line}`}><span className="log-index">{String(index + 1).padStart(2, "0")}</span><span className="log-bullet" /> <code>{line}</code></div>)}</div></Panel>
          </>}

          {!loading && !forecast && <div className="empty-state"><AlertTriangle /><h2>No dashboard data</h2><p>Check the FastAPI connection and run the pipeline again.</p><button className="run-button" onClick={retryAll}><RefreshCw size={15} /> Retry connection</button></div>}
          <footer className="footer"><span>GridSense AI · Energy Intelligence Platform</span><span>Designed for Tarkwa Nsuaem, Ghana</span></footer>
        </section>
      </div>
    </main>
  );
}
