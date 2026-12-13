# GridSense AI Dashboard

A Next.js App Router dashboard based on the supplied GridSense AI interface. It includes five views: Live Telemetry, Quantile Forecast, Tariff & Battery Arbitrage, Model Drift, and System Logs.

## 1. Requirements

- Node.js 20.9 or newer
- npm
- Your FastAPI backend (optional while developing: the dashboard displays clearly-labelled demo data if an API request fails)

## 2. Install and run

```bash
npm install
cp .env.example .env.local
npm run dev
```

Open http://localhost:3000.

## 3. FastAPI configuration

Set `NEXT_PUBLIC_API_BASE_URL` in `.env.local`, for example:

```env
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000
```

The API client currently expects these endpoints:

| Method | Path | Purpose |
|---|---|---|
| POST | `/forecast/24h` | 24-hour quantile forecast and battery optimisation |
| GET | `/telemetry/live?minutes=60` | Live telemetry and recent history |
| GET | `/monitoring/drift` | Model drift audit |
| GET | `/system/logs` | System log messages |

If your FastAPI routes use different paths, edit `lib/apiClient.ts`. If your response field names differ, map them to the interfaces in `types/gridsense.ts` or normalize the JSON in `lib/apiClient.ts`.

### Expected response shapes

The TypeScript interfaces in `types/gridsense.ts` document the JSON fields consumed by the dashboard. In particular:

- Forecast: `inference_latency_ms`, `next_hour_p10`, `next_hour_p50`, `next_hour_p90`, `hourly_forecast`, `local_shap_attributions`, `model_metrics`, `billing_summary`, and `battery_optimization`.
- Telemetry: `latest_metrics`, `frequency_hz`, `voltage_v`, and `history`.
- Drift: `status`, `ks_statistic`, `ks_threshold`, `ks_p_value`, `psi_score`, `psi_status`, `mean_shift_kwh`, `baseline_mean_kwh`, and `live_mean_kwh`.
- Logs: `{ "logs": ["..."] }`.

The demo dataset is illustrative only; it is not measured ECG data or a trained model's prediction.

## 4. Build for production

```bash
npm run build
npm start
```

## Project layout

```text
app/
  globals.css
  layout.tsx
  page.tsx
lib/
  apiClient.ts
types/
  gridsense.ts
.env.example
next.config.ts
package.json
tsconfig.json
```
