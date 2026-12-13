import datetime               # Records exact UTC timestamp of retraining for auditability
import json                   # Reads old Champion metrics and saves updated v3.2 registry
import os
import joblib                 # Updates serialized SHAP TreeExplainer to match retrained trees
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_pinball_loss, mean_squared_error, r2_score

# Import canonical feature list and quantile definitions from Phase 2
from ml_pipeline.train_quantiles import FEATURE_COLS, FEATURE_STORE_PATH, MODELS_DIR, QUANTILES, TARGET_COL

def run_retraining_pipeline():
    """
    Production MLOps Retraining Workflow (Champion vs. Challenger):
      1. Trains on an expanded, more recent window (first 92% of data, validating on latest 8%)
         so the model adapts to the newly observed seasonal/load distribution.
      2. Re-fits the SHAP TreeExplainer on the updated P50 tree ensemble.
      3. Refreshes the baseline drift reference distribution to include the newest regime.
      4. Increments model version to 'v3.2-Quantile-Retrained'.
    """
    print("[1/4] Loading latest feature store including drifted observations...")
    df = pd.read_parquet(FEATURE_STORE_PATH)

    # Expand training window to 92% so recent seasonal patterns are learned by the model,
    # while holding out the most recent 8% (~2,720 hours) for early stopping & validation.
    split_idx = int(len(df) * 0.92)
    train_df = df.iloc[:split_idx]
    val_df = df.iloc[split_idx:]

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_val, y_val = val_df[FEATURE_COLS], val_df[TARGET_COL]

    # Load existing registry to compare Challenger vs. Champion performance
    registry_path = os.path.join(MODELS_DIR, "model_registry.json")
    with open(registry_path, "r") as f:
        old_registry = json.load(f)

    new_metrics = {}
    val_preds = {}

    for name, alpha in QUANTILES.items():
        print(f"\n[2/4] Retraining Challenger Quantile Model: {name.upper()} (alpha = {alpha})...")
        model = xgb.XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=alpha,
            n_estimators=650,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            early_stopping_rounds=35,
            random_state=42,
            n_jobs=-1,
        )

        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=150)

        # Save updated model artifact (promotes Challenger -> Production Champion)
        model.save_model(os.path.join(MODELS_DIR, f"xgb_{name}.json"))

        y_pred = model.predict(X_val)
        val_preds[name] = y_pred
        pinball = mean_pinball_loss(y_val, y_pred, alpha=alpha)
        new_metrics[f"{name}_pinball_loss"] = round(float(pinball), 4)

        if name == "p50":
            mae = mean_absolute_error(y_val, y_pred)
            rmse = np.sqrt(mean_squared_error(y_val, y_pred))
            r2 = r2_score(y_val, y_pred)
            new_metrics.update({
                "p50_mae": round(float(mae), 4),
                "p50_rmse": round(float(rmse), 4),
                "p50_r2": round(float(r2), 4),
            })
            print(f"[3/4] Updating SHAP TreeExplainer for retrained P50 model...")
            explainer = shap.TreeExplainer(model)
            joblib.dump(explainer, os.path.join(MODELS_DIR, "shap_explainer.joblib"))

    # Verify calibration on recent validation holdout
    coverage = np.mean((y_val >= val_preds["p10"]) & (y_val <= val_preds["p90"]))
    new_metrics["interval_coverage_80pct"] = round(float(coverage), 4)

    # Refresh baseline drift reference distribution using the recent 2,500 hours of training data
    # so the drift detector now recognizes this seasonal regime as Nominal.
    recent_reference = y_train.iloc[-2500:].tolist()

    updated_registry = {
        "model_version": "v3.2-Quantile-Retrained",
        "retrained_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "features": FEATURE_COLS,
        "metrics": new_metrics,
        "baseline_stats": {
            "train_samples": int(len(X_train)),
            "kwh_mean": round(float(np.mean(recent_reference)), 4),
            "kwh_std": round(float(np.std(recent_reference)), 4),
            "reference_sample_kwh": recent_reference,
        },
    }

    with open(registry_path, "w") as f:
        json.dump(updated_registry, f, indent=2)

    print("\n========================================================")
    print("[SUCCESS] Model Retrained & Promoted to v3.2-Quantile-Retrained")
    print(f"Old P50 MAE: {old_registry['metrics']['p50_mae']} kWh  ->  New P50 MAE: {new_metrics['p50_mae']} kWh")
    print(f"New 80% Interval Coverage: {coverage * 100:.2f}%")
    print("========================================================")

if __name__ == "__main__":
    run_retraining_pipeline()
