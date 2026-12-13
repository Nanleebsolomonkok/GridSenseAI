import numpy as np
import pandas as pd
from ml_pipeline.features import build_feature_matrix

def test_unit_circle_midnight_continuity():
    """Mathematically verifies 23:00 and 00:00 are equidistant to 01:00 and 00:00."""
    idx = pd.date_range("2026-01-01 00:00:00", periods=200, freq="1h")
    df = pd.DataFrame({
        "kwh": np.random.uniform(0.5, 3.0, size=200),
        "temp_c": np.full(200, 25.0),
        "humidity_pct": np.full(200, 75.0),
    }, index=idx)

    feat = build_feature_matrix(df)
    row_23 = feat[feat["hour"] == 23].iloc[0]
    row_00 = feat[feat["hour"] == 0].iloc[0]
    row_01 = feat[feat["hour"] == 1].iloc[0]

    dist_23_to_00 = np.hypot(row_23["hour_sin"] - row_00["hour_sin"], row_23["hour_cos"] - row_00["hour_cos"])
    dist_01_to_00 = np.hypot(row_01["hour_sin"] - row_00["hour_sin"], row_01["hour_cos"] - row_00["hour_cos"])

    assert np.isclose(dist_23_to_00, dist_01_to_00, atol=1e-6)
    assert feat.isna().sum().sum() == 0

def test_no_future_data_leakage():
    """Proves changing a future target y_t does NOT alter rolling_mean_24h or lag features at time t."""
    idx = pd.date_range("2026-01-01 00:00:00", periods=200, freq="1h")
    df1 = pd.DataFrame({"kwh": np.ones(200), "temp_c": np.full(200, 24.0), "humidity_pct": np.full(200, 70.0)}, index=idx)
    df2 = df1.copy()

    # Spike the very last hour's actual consumption to 999 kWh
    df2.iloc[-1, df2.columns.get_loc("kwh")] = 999.0

    f1 = build_feature_matrix(df1)
    f2 = build_feature_matrix(df2)

    # All input features on the final row must remain 100% identical despite y_t changing
    feature_cols = [c for c in f1.columns if c != "kwh"]
    pd.testing.assert_series_equal(f1.iloc[-1][feature_cols], f2.iloc[-1][feature_cols])
