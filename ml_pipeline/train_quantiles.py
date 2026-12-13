import json       # Used to save our model evaluation metrics, feature schema, and baseline stats as JSON
import os         # Used to check if files/folders exist and create directories safely
import joblib     # Used to serialize (save) Python objects like our SHAP TreeExplainer to disk
import numpy as np
import pandas as pd
import shap       # Game-theory explainability library to calculate feature contributions (phi_i)
import xgboost as xgb  # Gradient Boosted Decision Trees library
from sklearn.metrics import (
    mean_absolute_error,      # Computes (1/N) * sum(|y - y_hat|)
    mean_pinball_loss,        # Computes asymmetric quantile loss L_alpha(y, y_hat)
    mean_squared_error,       # Computes (1/N) * sum((y - y_hat)^2)
    r2_score                  # Computes Coefficient of Determination: 1 - (SS_res / SS_tot)
)

# =============================================================================
# 1. CONFIGURATION & CONSTANTS
# =============================================================================
FEATURE_STORE_PATH = "data/processed/gridsense_features_v1.parquet"
MODELS_DIR = "models"

# Exact ordered list of input features (Matrix X) that the model expects during training & inference.
# Keeping this in one canonical list prevents "feature mismatch bugs" when serving predictions later.
FEATURE_COLS = [
    # Calendar & Topological (Unit Circle S^1) Time Features
    "hour", "day_of_week", "month", "is_weekend",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
    # Causal Autoregressive Lag Features (y_{t-k})
    "lag_1h", "lag_2h", "lag_3h", "lag_24h", "lag_168h",
    # Causal Rolling Momentum & Discrete Derivative Features
    "rolling_mean_24h", "rolling_std_24h", "rolling_max_24h", "diff_1h",
    # Thermodynamic Weather & ReLU Spline Features
    "temp_c", "humidity_pct", "cooling_degree", "heating_degree", "temp_humidity_idx"
]

# The target variable (Vector y) we want to predict: next-hour electricity demand in kWh
TARGET_COL = "kwh"

# Dictionary mapping model names to their target quantile probabilities (alpha in (0, 1)):
# - p10 (0.10): 10% chance actual usage is lower (optimistic floor)
# - p50 (0.50): 50% chance actual usage is lower/higher (median forecast)
# - p90 (0.90): 90% chance actual usage is lower (conservative peak risk ceiling)
QUANTILES = {
    "p10": 0.10,
    "p50": 0.50,
    "p90": 0.90
}

# =============================================================================
# 2. CHRONOLOGICAL DATA SPLITTING (NO RANDOM SHUFFLING!)
# =============================================================================
def chronological_split(df: pd.DataFrame):
    """
    Splits time-series data strictly in chronological order:
      - First 80%  -> Training Set   (Model learns patterns here)
      - Next 10%   -> Validation Set (Used for early stopping to prevent overfitting)
      - Final 10%  -> Test Set       (Unseen future data used for honest final grading)

    Why NOT random split? Random splitting lets future rows leak into training,
    allowing the model to memorize surrounding timestamps instead of truly forecasting.
    """
    n = len(df)
    train_end = int(n * 0.80)  # Index where 80% ends
    val_end = int(n * 0.90)    # Index where 90% ends

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df

# =============================================================================
# 3. MAIN PROBABILISTIC TRAINING & EXPLAINABILITY PIPELINE
# =============================================================================
def train_all_quantiles():
    # Guardrail: Stop immediately with a clear message if Phase 1B hasn't been run yet
    if not os.path.exists(FEATURE_STORE_PATH):
        raise FileNotFoundError(f"Missing {FEATURE_STORE_PATH}. Run ml_pipeline/features.py first.")

    # Create 'models/' directory if it doesn't already exist
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Load our engineered feature matrix from Parquet
    print("[1/4] Loading engineered feature store...")
    df = pd.read_parquet(FEATURE_STORE_PATH)
    train_df, val_df, test_df = chronological_split(df)

    # Separate input feature matrices (X) from target consumption vectors (y)
    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_val, y_val = val_df[FEATURE_COLS], val_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]

    # Dictionary to store schema, validation metrics, and baseline stats for production monitoring
    registry = {
        "features": FEATURE_COLS,
        "metrics": {},
        "baseline_stats": {}
    }

    # Store test-set predictions for each quantile so we can check interval coverage afterward
    preds_test = {}

    # Loop through p10, p50, and p90 and train a dedicated gradient boosted model for each
    for name, alpha in QUANTILES.items():
        print(f"\n[2/4] Training Quantile Model: {name.upper()} (alpha = {alpha})...")

        model = xgb.XGBRegressor(
            # 'reg:quantileerror' tells XGBoost to minimize Pinball Loss L_alpha instead of MSE
            objective="reg:quantileerror",
            quantile_alpha=alpha,

            # Maximum number of sequential decision trees to build
            n_estimators=600,

            # Shrinkage step size (eta): scales each tree's contribution by 0.03 to prevent overfitting
            learning_rate=0.03,

            # Maximum depth of each tree (2^6 = 64 leaves max); captures feature interactions without memorizing noise
            max_depth=6,

            # Randomly sample 80% of training rows per tree (Stochastic Gradient Boosting reduces variance)
            subsample=0.8,

            # Randomly sample 80% of features per tree (forces trees not to rely solely on lag_1h)
            colsample_bytree=0.8,

            # Stop training early if validation Pinball Loss doesn't improve for 35 consecutive trees
            early_stopping_rounds=35,

            # Fixed seed ensures reproducible results every time you run the script
            random_state=42,

            # Use all available CPU cores for fast training
            n_jobs=-1
        )

        # Fit the model on X_train while monitoring generalization error on X_val
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=100  # Print validation progress every 100 trees
        )

        # Save the trained tree structure to disk in lightweight JSON format
        model_path = os.path.join(MODELS_DIR, f"xgb_{name}.json")
        model.save_model(model_path)

        # Generate predictions on the completely unseen Test Set
        y_pred = model.predict(X_test)
        preds_test[name] = y_pred

        # Calculate Pinball Loss: lower means better quantile calibration
        pinball = mean_pinball_loss(y_test, y_pred, alpha=alpha)
        registry["metrics"][f"{name}_pinball_loss"] = round(float(pinball), 4)
        print(f"      -> {name.upper()} Test Pinball Loss: {pinball:.4f}")

        # For the median (P50) model, also compute standard point-forecast metrics & build SHAP
        if name == "p50":
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)

            registry["metrics"].update({
                "p50_mae": round(float(mae), 4),
                "p50_rmse": round(float(rmse), 4),
                "p50_r2": round(float(r2), 4)
            })
            print(f"      -> P50 Point Metrics | MAE: {mae:.4f} kWh | RMSE: {rmse:.4f} kWh | R²: {r2:.4f}")

            # Build SHAP TreeExplainer: computes exact Shapley feature attributions in O(TLD^2) time
            print("[3/4] Fitting SHAP TreeExplainer on P50 model for real-time explainability...")
            explainer = shap.TreeExplainer(model)
            joblib.dump(explainer, os.path.join(MODELS_DIR, "shap_explainer.joblib"))

    # =========================================================================
    # 4. EMPIRICAL COVERAGE CHECK & BASELINE DRIFT SNAPSHOT
    # =========================================================================
    # Check what percentage of actual test readings fell inside our [P10, P90] band.
    # Mathematically, P90 - P10 = 0.90 - 0.10 = 0.80 (80% theoretical coverage).
    in_interval = (y_test >= preds_test["p10"]) & (y_test <= preds_test["p90"])
    coverage = np.mean(in_interval)
    registry["metrics"]["interval_coverage_80pct"] = round(float(coverage), 4)
    print(f"\n[4/4] Calibration Check: {coverage * 100:.2f}% of unseen actuals fell within [P10, P90] (Target: ~80%)")

    # Save summary statistics + 5,000 reference samples of training data so Phase 5
    # can run Kolmogorov-Smirnov (KS) drift tests against live incoming meter streams.
    registry["baseline_stats"] = {
        "train_samples": int(len(X_train)),
        "kwh_mean": round(float(y_train.mean()), 4),
        "kwh_std": round(float(y_train.std()), 4),
        "reference_sample_kwh": y_train.sample(min(5000, len(y_train)), random_state=42).tolist()
    }

    # Write the complete model registry JSON to disk
    registry_path = os.path.join(MODELS_DIR, "model_registry.json")
    with open(registry_path, "w") as f:
        json.dump(registry, f, indent=2)

    print(f"\n[SUCCESS] Phase 2 Complete! Models, SHAP explainer, and registry saved to '{MODELS_DIR}/'.")

if __name__ == "__main__":
    train_all_quantiles()
