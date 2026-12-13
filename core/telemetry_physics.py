import numpy as np  # Used for square root and safe arccos clipping


def compute_ac_power_metrics(active_kw: float, reactive_kvar: float, voltage_v: float) -> dict:
    """
    Computes AC electrical metrics for the Live Telemetry tab using the Complex Power Triangle:
      - Apparent Power: S = sqrt(P^2 + Q^2) in kVA
      - Power Factor:   PF = cos(phi) = P / S
    """
    # Vector magnitude of active power P (kW) and reactive power Q (kVAR)
    apparent_kva = float(np.sqrt(active_kw**2 + reactive_kvar**2))

    # Ratio of useful working power to total apparent power (guard against 0/0 division)
    power_factor = float(active_kw / apparent_kva) if apparent_kva > 1e-6 else 1.0

    # Phase angle phi in degrees between voltage and current waveforms
    phase_angle_deg = float(np.degrees(np.arccos(np.clip(power_factor, 0.0, 1.0))))

    # Flag a voltage sag if line voltage drops more than 10% below 230V nominal (< 207V)
    voltage_status = "Sag Warning" if voltage_v < 207.0 else "Nominal"

    return {
        "active_kw": round(active_kw, 3),
        "reactive_kvar": round(reactive_kvar, 3),
        "apparent_kva": round(apparent_kva, 3),
        "power_factor": round(power_factor, 3),
        "phase_angle_deg": round(phase_angle_deg, 1),
        "voltage_status": voltage_status,
    }
