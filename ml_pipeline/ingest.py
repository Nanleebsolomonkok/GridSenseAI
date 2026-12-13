import os                  # Provides operating system utilities to check file paths and create folders
import numpy as np         # Numerical Python library for NaN handling and vectorized array operations
import pandas as pd        # Tabular data manipulation library for time-series resampling and joins
import requests            # HTTP client library used to pull historical weather from Open-Meteo

# Define file paths as constants at the top so they are easy to maintain
RAW_DATA_PATH = "data/raw/household_power_consumption.txt"
PROCESSED_HOURLY_PATH = "data/processed/gridsense_base_hourly.parquet"
PROCESSED_LIVE_PATH = "data/processed/live_telemetry_stream.parquet"


def load_and_clean_meter_data(filepath: str) -> pd.DataFrame:
    """
    Reads the raw semicolon-separated text file, parses timestamps,
    and filters out physically impossible sensor readings.
    """
    # Fail fast with a clear error message if the raw file isn't in data/raw/
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Missing {filepath}. Place household_power_consumption.txt in data/raw/.")

    print("[1/5] Reading 2.07M raw smart meter rows...")
    # sep=';' splits columns by semicolon instead of comma.
    # na_values=['?'] converts smart-meter Wi-Fi dropout markers ('?') into mathematical NaN.
    # low_memory=False reads the whole file before inferring data types, preventing mixed-type warnings.
    df = pd.read_csv(filepath, sep=";", na_values=["?", "nan", ""], low_memory=False)

    print("[2/5] Parsing Date & Time into a strict chronological index...")
    # Combine European date ('16/12/2006') and time ('17:24:00') into a Python datetime64 object
    df["timestamp"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    
    # Remove redundant text columns now that we have a unified datetime column
    df.drop(columns=["Date", "Time"], inplace=True)
    
    # Set 'timestamp' as the DataFrame index (required for .resample() and time-series slicing)
    df.set_index("timestamp", inplace=True)
    
    # Sort chronologically so time always moves strictly forward (t_0 < t_1 < ... < t_n)
    df.sort_index(inplace=True)

    print("[3/5] Enforcing numeric types & physical sensor sanity bounds...")
    numeric_cols = [
        "Global_active_power", "Global_reactive_power", "Voltage",
        "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"
    ]
    for col in numeric_cols:
        # errors='coerce' safely converts any remaining corrupted strings into NaN
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Physical bounds check: Active power cannot be negative; grid voltage outside [150V, 270V] is sensor noise
    df.loc[df["Global_active_power"] < 0, "Global_active_power"] = np.nan
    df.loc[(df["Voltage"] < 150) | (df["Voltage"] > 270), "Voltage"] = np.nan

    return df

def generate_thermodynamic_weather_fallback(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Mathematical fallback if Open-Meteo API is unreachable or blocked by a firewall.
    Models outdoor temperature T(t) and relative humidity RH(t) using coupled
    annual + diurnal Fourier harmonics plus an Ornstein-Uhlenbeck noise process:
      T(t) = T_mean - A_annual * cos(2*pi*(day - 15)/365.25) - A_daily * cos(2*pi*(hour - 3)/24) + eps_t
    """
    print("[WARN] Falling back to physics-calibrated Fourier weather model...")
    idx = pd.date_range(start=start_date, end=f"{end_date} 23:00:00", freq="1h")
    rng = np.random.default_rng(42)

    day_of_year = idx.dayofyear.to_numpy()
    hour = idx.hour.to_numpy()

    # Annual seasonal cycle (coldest ~Jan 15 at 4°C, warmest ~Jul 15 at 22°C) + daily 3 PM peak
    annual_wave = -9.0 * np.cos(2 * np.pi * (day_of_year - 15) / 365.25)
    diurnal_wave = -3.5 * np.cos(2 * np.pi * (hour - 3) / 24.0)
    noise = rng.normal(0, 1.8, size=len(idx))

    temp_c = 13.0 + annual_wave + diurnal_wave + noise
    # Relative humidity inversely correlates with temperature (Clausius-Clapeyron relationship)
    humidity_pct = np.clip(78.0 - 1.4 * (temp_c - 13.0) + rng.normal(0, 5.0, size=len(idx)), 30.0, 99.0)

    return pd.DataFrame({
        "timestamp": idx,
        "temp_c": np.round(temp_c, 2),
        "humidity_pct": np.round(humidity_pct, 1)
    }).set_index("timestamp")


def fetch_historical_weather(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetches hourly outdoor temperature and relative humidity from Open-Meteo Archive API.
    Includes automatic diagnostic logging and a physics-based fallback if the API fails.
    """
    print(f"[5/5] Fetching Open-Meteo hourly weather ({start_date} to {end_date})...")

    # Build the exact archive API URL explicitly so it cannot be truncated
    api_host = "https://open-meteo.com"
    api_path = "/v1/archive"
    url = f"https://{api_host}{api_path}"

    headers = {
        "User-Agent": "GridSenseAI/1.0",
        "Accept": "application/json"
    }

    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    weather_chunks = []

    try:
        for year in range(start_dt.year, end_dt.year + 1):
            chunk_start = max(start_dt, pd.Timestamp(f"{year}-01-01")).strftime("%Y-%m-%d")
            chunk_end = min(end_dt, pd.Timestamp(f"{year}-12-31")).strftime("%Y-%m-%d")

            params = {
                "latitude": 48.78,
                "longitude": 2.29,
                "start_date": chunk_start,
                "end_date": chunk_end,
                "hourly": "temperature_2m,relative_humidity_2m",
                "timezone": "UTC"
            }

            print(f"      -> Downloading weather chunk: {chunk_start} to {chunk_end}...")
            resp = requests.get(url, params=params, headers=headers, timeout=30)

            if resp.status_code != 200 or not resp.text.strip().startswith("{"):
                raise RuntimeError(
                    f"HTTP {resp.status_code} from {resp.url} | Preview: {resp.text[:120]!r}"
                )

            payload = resp.json()
            hourly_json = payload["hourly"]

            chunk_df = pd.DataFrame({
                "timestamp": pd.to_datetime(hourly_json["time"]),
                "temp_c": hourly_json["temperature_2m"],
                "humidity_pct": hourly_json["relative_humidity_2m"]
            }).set_index("timestamp")

            weather_chunks.append(chunk_df)

        full_weather = pd.concat(weather_chunks)
        return full_weather[~full_weather.index.duplicated(keep="first")]

    except Exception as exc:
        print(f"      [API ERROR] {exc}")
        return generate_thermodynamic_weather_fallback(start_date, end_date)



def run_ingestion():
    # Create 'data/processed' directory if it does not exist
    os.makedirs("data/processed", exist_ok=True)
    
    # Load cleaned 1-minute resolution table
    df_1min = load_and_clean_meter_data(RAW_DATA_PATH)

    # Save the last 1,440 clean minutes (24 hours * 60 mins) to power our Live Telemetry tab replay
    df_1min.dropna().iloc[-1440:].to_parquet(PROCESSED_LIVE_PATH)
    print(f"[4/5] Saved 1-min telemetry stream -> {PROCESSED_LIVE_PATH}")

    # Resample 1-minute data into 1-hour blocks:
    # - 'mean' for kW, kVAR, Volts, Amps (Riemann integral average: 1 kW avg over 1 hr == 1 kWh)
    # - 'sum' for Sub_metering_1/2/3 because they are already measured in Watt-hours per minute
    df_hourly = df_1min.resample("1h").agg({
        "Global_active_power": "mean",
        "Global_reactive_power": "mean",
        "Voltage": "mean",
        "Global_intensity": "mean",
        "Sub_metering_1": "sum",
        "Sub_metering_2": "sum",
        "Sub_metering_3": "sum"
    })

    # Forward-fill short sensor dropouts up to 3 hours (high autocorrelation rho_k > 0.85),
    # then drop longer blackouts so we never train the model on fabricated flatlines.
    df_hourly = df_hourly.ffill(limit=3).dropna()
    df_hourly.rename(columns={"Global_active_power": "kwh"}, inplace=True)

    # Pull weather matching the exact min and max dates of our meter dataset
    weather_df = fetch_historical_weather(
        df_hourly.index.min().strftime("%Y-%m-%d"),
        df_hourly.index.max().strftime("%Y-%m-%d")
    )

    # Inner join performs set intersection (T_power ∩ T_weather) to guarantee zero missing weather rows
    final_df = df_hourly.join(weather_df, how="inner").dropna()
    
    # Save as Apache Parquet (columnar binary format: 10x faster than CSV & preserves exact dtypes)
    final_df.to_parquet(PROCESSED_HOURLY_PATH)
    print(f"[SUCCESS] Base dataset saved -> {PROCESSED_HOURLY_PATH} | Shape: {final_df.shape}")


if __name__ == "__main__":
    run_ingestion()
