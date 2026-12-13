import numpy as np     # Used for fallback diurnal temperature curve math
import requests        # HTTP client for calling Open-Meteo's live forecast API


def get_24h_weather_forecast(
    lat: float = 5.30,
    lon: float = -1.99,
    start_hour: int = 0,
) -> list[dict]:
    """
    Fetches the next 24 hours of hourly temperature (°C) and relative humidity (%)
    from Open-Meteo's live forecast API for the given coordinates (default: Tarkwa, Ghana),
    aligned to start_hour (0-23). Falls back cleanly to a tropical diurnal curve if offline.
    """
    offset = int(start_hour) % 24
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "temperature_2m,relative_humidity_2m",
        "forecast_days": 2,  # Pull 48 hours so slicing from start_hour always yields 24 future hours
        "timezone": "auto",
    }

    try:
        # Short 5-second timeout so live API requests remain fast even on slow connections
        resp = requests.get(url, params=params, timeout=5)
        resp.raise_for_status()
        hourly = resp.json()["hourly"]
        temps = hourly["temperature_2m"][offset : offset + 24]
        humidities = hourly["relative_humidity_2m"][offset : offset + 24]
        if len(temps) < 24 or len(humidities) < 24:
            raise ValueError("Insufficient hourly forecast horizon returned by Open-Meteo")

        return [
            {
                "temp_c": float(temps[i]),
                "humidity_pct": float(humidities[i]),
            }
            for i in range(24)
        ]

    except Exception:
        # Graceful offline fallback calibrated to Tarkwa's tropical climate (~24°C night, ~31°C afternoon)
        fallback = []
        for step in range(24):
            h = (offset + step) % 24
            temp = 27.5 - 3.5 * np.cos(2 * np.pi * (h - 4) / 24.0)
            humidity = np.clip(78.0 - 1.5 * (temp - 27.5), 55.0, 95.0)
            fallback.append({
                "temp_c": round(float(temp), 1),
                "humidity_pct": round(float(humidity), 1),
            })
        return fallback
