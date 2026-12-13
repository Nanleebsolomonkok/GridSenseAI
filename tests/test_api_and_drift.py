import json
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from api.main import app
from api.weather_client import get_24h_weather_forecast
from ml_pipeline.drift_monitor import evaluate_data_drift


class TestWeatherClient(unittest.TestCase):
    @patch("api.weather_client.requests.get")
    def test_open_meteo_endpoint_and_start_hour_alignment(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "hourly": {
                "temperature_2m": [float(i) for i in range(48)],
                "relative_humidity_2m": [float(50 + i) for i in range(48)],
            }
        }
        mock_get.return_value = mock_resp

        forecast = get_24h_weather_forecast(5.3, -1.99, start_hour=19)
        called_url = mock_get.call_args.args[0]
        self.assertEqual(called_url, "https://api.open-meteo.com/v1/forecast")
        self.assertEqual(len(forecast), 24)
        self.assertEqual(forecast[0]["temp_c"], 19.0)
        self.assertEqual(forecast[23]["temp_c"], 42.0)

    @patch("api.weather_client.requests.get", side_effect=RuntimeError("offline"))
    def test_offline_fallback_returns_24_hours(self, _mock_get):
        forecast = get_24h_weather_forecast(5.3, -1.99, start_hour=19)
        self.assertEqual(len(forecast), 24)
        self.assertTrue(all("temp_c" in pt and "humidity_pct" in pt for pt in forecast))


class TestDriftMonitor(unittest.TestCase):
    def test_nominal_vs_drifted_samples(self):
        with open("models/model_registry.json", "r") as f:
            ref = json.load(f)["baseline_stats"]["reference_sample_kwh"]

        nominal = evaluate_data_drift(ref[:500])
        self.assertFalse(nominal["drift_detected"])
        self.assertEqual(nominal["status"], "Nominal")

        shifted = [x + 5.0 for x in ref[:500]]
        drifted = evaluate_data_drift(shifted)
        self.assertTrue(drifted["drift_detected"])
        self.assertIn("Drift Alert", drifted["status"])


class TestFastAPIEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._client_cm = TestClient(app)
        cls.client = cls._client_cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._client_cm.__exit__(None, None, None)

    def test_health_and_logs(self):
        health = self.client.get("/api/v1/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "online")

        logs = self.client.get("/api/v1/system/logs")
        self.assertEqual(logs.status_code, 200)
        self.assertIsInstance(logs.json()["logs"], list)

    @patch("api.main.get_24h_weather_forecast")
    def test_forecast_24h_and_validation(self, mock_weather):
        mock_weather.return_value = [{"temp_c": 28.0, "humidity_pct": 75.0}] * 24
        payload = {
            "target_hour": 19,
            "day_of_week": 2,
            "month": 12,
            "lag_1h": 2.16,
            "lag_2h": 1.85,
            "lag_24h": 2.05,
            "rolling_mean_24h": 1.67,
            "customer_class": "commercial",
            "battery_capacity_kwh": 100.0,
            "initial_soc_pct": 68.0,
            "max_power_kw": 25.0,
            "latitude": 5.3,
            "longitude": -1.99,
        }
        res = self.client.post("/api/v1/forecast/24h", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(len(data["forecast_24h"]), 24)
        self.assertEqual(data["forecast_24h"][0]["hour"], 19)
        self.assertLessEqual(data["next_hour_p10"], data["next_hour_p50"])
        self.assertLessEqual(data["next_hour_p50"], data["next_hour_p90"])

        # Zero battery capacity should succeed cleanly without ZeroDivisionError
        zero_ess = dict(payload, battery_capacity_kwh=0.0)
        res_zero = self.client.post("/api/v1/forecast/24h", json=zero_ess)
        self.assertEqual(res_zero.status_code, 200)
        self.assertEqual(res_zero.json()["battery_optimization"]["projected_daily_savings_ghs"], 0.0)

        # Invalid lag_1h <= 0 should return HTTP 422
        invalid = dict(payload, lag_1h=0.0)
        res_422 = self.client.post("/api/v1/forecast/24h", json=invalid)
        self.assertEqual(res_422.status_code, 422)

    def test_telemetry_and_drift_endpoints(self):
        tel = self.client.get("/api/v1/telemetry/live?window_minutes=30")
        self.assertEqual(tel.status_code, 200)
        tel_data = tel.json()
        self.assertEqual(len(tel_data["feeders"]), 4)
        self.assertEqual(len(tel_data["stream"]), 30)
        self.assertIn("apparent_kva", tel_data["latest_metrics"])

        drift = self.client.get("/api/v1/drift/audit")
        self.assertEqual(drift.status_code, 200)
        self.assertIn("drift_detected", drift.json())


if __name__ == "__main__":
    unittest.main()

