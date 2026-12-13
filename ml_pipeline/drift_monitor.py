import json                  # Standard library to read our saved baseline stats from model_registry.json
import numpy as np           # Numerical array library for quantile binning, histograms, and natural logarithms
from scipy.stats import ks_2samp  # Scientific Python implementation of the Two-Sample Kolmogorov-Smirnov test

# Path to the JSON registry generated during Phase 2 (train_quantiles.py)
# This file holds the 5,000 reference kWh readings from our original training data.
REGISTRY_PATH = "models/model_registry.json"


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """
    Computes the Population Stability Index (PSI) between a reference (training) distribution
    and a current (live production) distribution.

    Mathematical Formula (Symmetric Kullback-Leibler / Jeffreys Divergence):
        PSI = sum_{b=1}^{B} ( (P_live(b) - P_train(b)) * ln( P_live(b) / P_train(b) ) )

    Why PSI?
      - If P_live(b) == P_train(b), then ln(1) = 0, so PSI = 0.0 (zero drift).
      - Because (P_live - P_train) and ln(P_live / P_train) always share the same sign
        (both positive when live > train, both negative when live < train), their product
        is ALWAYS >= 0, measuring total distributional divergence across all buckets.
    """
    # Step 1: Generate evenly spaced percentile cutoffs: [0, 10, 20, ..., 100] for 10 bins.
    # Why quantile bins instead of equal-width bins? Because electricity usage is right-skewed
    # (many low overnight readings, fewer high evening spikes). Quantile binning guarantees each
    # reference bin holds roughly 10% of the training data, preventing empty buckets.
    quantiles = np.linspace(0, 100, bins + 1)

    # Step 2: Find the actual kWh values corresponding to those percentiles in the training set.
    bin_edges = np.percentile(reference, quantiles)

    # Step 3: Set the outermost edges to -infinity and +infinity.
    # Why? In live production, a building might draw 12.0 kWh (higher than anything seen in training).
    # Setting outer boundaries to +-inf guarantees extreme outliers are still counted rather than dropped.
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    # Step 4: Count how many observations fall into each bin for both training and live arrays.
    # np.histogram returns (counts_array, edges_array); we use '_' to ignore the redundant edges.
    ref_counts, _ = np.histogram(reference, bins=bin_edges)
    cur_counts, _ = np.histogram(current, bins=bin_edges)

    # Step 5: Convert raw counts into empirical probabilities (fractions summing to 1.0).
    # CRITICAL NUMERICAL GUARDRAIL: np.clip(..., 1e-6, 1.0) replaces 0% with 0.0001%.
    # Without this, if a live bin has 0 samples, ln(0 / P_train) = -infinity and crashes the pipeline!
    ref_pct = np.clip(ref_counts / len(reference), 1e-6, 1.0)
    cur_pct = np.clip(cur_counts / len(current), 1e-6, 1.0)

    # Step 6: Apply the exact PSI divergence formula across all 10 bins and sum them up.
    psi_value = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

    # Round to 4 decimal places for clean JSON serialization and dashboard display
    return round(psi_value, 4)


def evaluate_data_drift(live_kwh_samples: list[float], registry_path: str = REGISTRY_PATH) -> dict:
    """
    Runs a complete statistical drift audit comparing live smart-meter readings against
    the historical training baseline stored in model_registry.json.

    Combines two complementary statistical tests:
      1. Kolmogorov-Smirnov (KS) Test -> Non-parametric test measuring maximum vertical gap
         between two Empirical Cumulative Distribution Functions (ECDFs).
      2. Population Stability Index (PSI) -> Information-theoretic divergence across decile bins.
    """
    # Step 1: Open the model registry JSON and load the saved training distribution snapshot.
    with open(registry_path, "r") as f:
        registry = json.load(f)

    # Convert both Python lists into contiguous 64-bit NumPy float arrays for fast vectorized math.
    ref_array = np.array(registry["baseline_stats"]["reference_sample_kwh"], dtype=float)
    live_array = np.array(live_kwh_samples, dtype=float)

    # Step 2: Run the Two-Sample Kolmogorov-Smirnov Hypothesis Test:
    #   Null Hypothesis (H_0): Live data and training data are drawn from the exact same distribution.
    #   Statistic D_{n,m} = sup_x | F_train(x) - F_live(x) |  (largest vertical distance between CDF curves)
    #   p_value: Probability of seeing a gap >= D_{n,m} purely by random sampling chance.
    ks_stat, p_value = ks_2samp(ref_array, live_array)

    # Step 3: Compute the Population Stability Index (PSI) across 10 decile bins.
    psi_score = compute_psi(ref_array, live_array, bins=10)

    # Step 4: Calculate first-moment (mean) shift in kWh to show direction of drift (+ = load grew).
    ref_mean = float(np.mean(ref_array))
    live_mean = float(np.mean(live_array))
    mean_shift = round(live_mean - ref_mean, 4)

    # Step 5: Apply production engineering alerting thresholds:
    #   - KS Statistic > 0.15 means the cumulative distribution has shifted by more than 15 percentage points.
    #   - PSI > 0.25 is the industry standard threshold for major distributional shift.
    drift_detected = bool(ks_stat > 0.15 or psi_score > 0.25)

    # Map numeric scores to clear operational status labels for the frontend UI badges.
    status = "Drift Alert (Retrain Recommended)" if drift_detected else "Nominal"
    psi_label = (
        "Stable" if psi_score < 0.10
        else ("Moderate Shift" if psi_score < 0.25 else "Severe Drift")
    )

    # Return a clean, JSON-serializable audit dictionary for FastAPI and the dashboard.
    return {
        "ks_statistic": round(float(ks_stat), 4),
        "ks_p_value": round(float(p_value), 4),
        "ks_threshold": 0.15,
        "psi_score": psi_score,
        "psi_status": psi_label,
        "baseline_mean_kwh": round(ref_mean, 4),
        "live_mean_kwh": round(live_mean, 4),
        "mean_shift_kwh": mean_shift,
        "drift_detected": drift_detected,
        "status": status
    }
