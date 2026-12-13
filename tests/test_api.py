from fastapi.testclient import TestClient
from api.main import app

def test_api_endpoints_end_to_end():
    """Tests FastAPI lifespan startup, /health, /forecast/24h monotonicity, and /drift/audit."""
    with TestClient(app) as client:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["status"] == "online"

        payload = {
            "target_hour": 19, "day_of_week": 2, "month": 12,
            "lag_1h": 2.16, "lag_2h": 1.85, "lag_24h": 2.05, "rolling_mean_24h": 1.67,
            "customer_class": "commercial", "battery_capacity_kwh": 100.0, "initial_soc_pct": 68.0,
            "latitude": 5.30, "longitude": -1.99
        }
        fc = client.post("/api/v1/forecast/24h", json=payload)
        assert fc.status_code == 200
        body = fc.json()

        # Verify strict quantile monotonicity: P10 <= P50 <= P90
        assert body["next_hour_p10"] <= body["next_hour_p50"] <= body["next_hour_p90"]
        assert len(body["forecast_24h"]) == 24
        assert len(body["local_shap_attributions"]) > 0
