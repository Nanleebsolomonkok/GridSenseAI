import argparse
import os
import pandas as pd

from ml_pipeline.drift_monitor import REGISTRY_PATH, evaluate_data_drift
from ml_pipeline.train_quantiles import FEATURE_STORE_PATH, TARGET_COL, train_all_quantiles


def check_and_retrain(
    window_hours: int = 720,
    force: bool = False,
    feature_store_path: str = FEATURE_STORE_PATH,
    registry_path: str = REGISTRY_PATH,
) -> dict:
    """
    Evaluates production data drift on the latest window of smart-meter readings and
    triggers quantile model retraining when drift is detected (or when force=True).
    """
    if not os.path.exists(feature_store_path):
        raise FileNotFoundError(
            f"Missing {feature_store_path}. Run ml_pipeline/features.py before drift-triggered retraining."
        )

    df = pd.read_parquet(feature_store_path)
    recent_kwh = df[TARGET_COL].iloc[-window_hours:].tolist()
    audit = evaluate_data_drift(recent_kwh, registry_path=registry_path)

    retrained = False
    if force or audit["drift_detected"]:
        train_all_quantiles()
        retrained = True

    return {
        "audit": audit,
        "retrained": retrained,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run KS + PSI drift audit and retrain XGBoost quantile models when drift is detected."
    )
    parser.add_argument("--window-hours", type=int, default=720, help="Trailing hours to audit (default: 720)")
    parser.add_argument("--force", action="store_true", help="Retrain models even when drift_detected is False")
    args = parser.parse_args()

    result = check_and_retrain(window_hours=args.window_hours, force=args.force)
    print(f"Drift status: {result['audit']['status']} | Retrained: {result['retrained']}")


if __name__ == "__main__":
    main()

