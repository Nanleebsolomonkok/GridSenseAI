import numpy as np  # Used for square-root efficiency splitting and safe bounds

def get_hourly_tou_tariff_ghs(hour: int) -> float:
    """
    Returns the Time-of-Use (ToU) electricity tariff in GHS/kWh for a given hour (0-23):
      - Off-Peak (00:00 - 05:00): GHS 0.85 / kWh
      - Standard (06:00 - 17:00): GHS 1.45 / kWh
      - Peak     (18:00 - 22:00): GHS 1.90 / kWh
      - Shoulder (23:00):         GHS 1.15 / kWh
    """
    if 0 <= hour <= 5:
        return 0.85
    elif 18 <= hour <= 22:
        return 1.90
    elif hour == 23:
        return 1.15
    else:
        return 1.45

def optimize_24h_battery_dispatch(
    forecast_24h: list[dict],
    battery_capacity_kwh: float = 100.0,
    initial_soc_pct: float = 68.0,
    max_power_kw: float = 35.0,
    round_trip_efficiency: float = 0.924,
) -> dict:
    """
    Simulates a 24-hour energy-balanced ESS Battery Arbitrage & Peak-Shaving schedule.

    Mathematical Fix (Energy Conservation):
      Instead of blindly charging the battery to 95% overnight (which wastes money buying
      surplus kWh that won't be used during the day), we set the recharge target strictly equal
      to the energy discharged during the peak window (18:00-22:00) divided by round-trip
      efficiency eta^2:
          E_recharge_target = initial_energy + (E_peak_discharged / round_trip_efficiency)
    """
    # Split round-trip efficiency symmetrically into one-way charge & discharge efficiency:
    # eta_charge * eta_discharge = 0.924  =>  eta = sqrt(0.924) ≈ 0.9612
    eta = float(np.sqrt(round_trip_efficiency))
    battery_capacity_kwh = max(0.0, float(battery_capacity_kwh))
    max_power_kw = max(0.0, float(max_power_kw))

    # LiFePO4 battery health protection limits: keep State of Charge within [15%, 95%]
    min_energy_kwh = 0.15 * battery_capacity_kwh
    max_energy_kwh = 0.95 * battery_capacity_kwh

    initial_energy_kwh = (initial_soc_pct / 100.0) * battery_capacity_kwh if battery_capacity_kwh > 0 else 0.0
    current_energy_kwh = initial_energy_kwh

    # Pre-calculate total peak energy required across evening peak hours (18:00 - 22:00)
    # using the conservative P90 ceiling so we never over-buy cheap power we cannot arbitrage.
    peak_demand_p90_kwh = sum(
        min(float(step["p90"]), max_power_kw)
        for step in forecast_24h
        if 18 <= int(step["hour"]) <= 22
    )

    # Target energy level after overnight off-peak charging: restore initial_energy_kwh
    # so the 24-hour cycle is energy-neutral (zero stranded overnight energy cost).
    target_recharge_kwh = min(
        max_energy_kwh,
        max(initial_energy_kwh, min_energy_kwh + (peak_demand_p90_kwh / eta)),
    )

    schedule = []
    total_baseline_cost_ghs = 0.0
    total_optimized_cost_ghs = 0.0

    for step in forecast_24h:
        hour = int(step["hour"])
        p50_load = float(step["p50"])
        p90_load = float(step["p90"])
        tariff = get_hourly_tou_tariff_ghs(hour)

        # Baseline cost if buying 100% of P50 demand directly from the utility grid
        baseline_cost = p50_load * tariff
        total_baseline_cost_ghs += baseline_cost

        battery_action_kw = 0.0  # (+) = discharging to load, (-) = charging from grid
        mode = "No ESS Capacity" if battery_capacity_kwh <= 0.0 else "Idle / Grid Pass-Through"

        # 1. PEAK ARBITRAGE WINDOW (18:00 - 22:00): Shave peak demand using stored battery energy
        if battery_capacity_kwh > 0.0 and 18 <= hour <= 22 and current_energy_kwh > min_energy_kwh:
            available_discharge_kwh = (current_energy_kwh - min_energy_kwh) * eta
            # Shave up to P50 load (bounded by P90 inverter reserve & available SoC)
            discharge_kw = min(p50_load, p90_load, max_power_kw, available_discharge_kwh)

            battery_action_kw = round(discharge_kw, 3)
            current_energy_kwh -= discharge_kw / eta
            mode = "ESS Peak Discharge"

        # 2. OFF-PEAK RECHARGE WINDOW (00:00 - 05:00): Replenish ONLY what was/will be used at peak
        elif battery_capacity_kwh > 0.0 and 0 <= hour <= 5 and current_energy_kwh < target_recharge_kwh:
            energy_needed_kwh = (target_recharge_kwh - current_energy_kwh) / eta
            charge_kw = min(max_power_kw, energy_needed_kwh)

            battery_action_kw = round(-charge_kw, 3)
            current_energy_kwh += charge_kw * eta
            mode = "Off-Peak Base Charge"

        # Net power imported from the grid after battery dispatch
        net_grid_kwh = max(0.0, p50_load - battery_action_kw)
        optimized_cost = net_grid_kwh * tariff
        total_optimized_cost_ghs += optimized_cost

        soc_pct = round((current_energy_kwh / battery_capacity_kwh) * 100.0, 1) if battery_capacity_kwh > 0.0 else 0.0

        schedule.append({
            "hour": f"{hour:02d}:00",
            "tariff_ghs_kwh": tariff,
            "p50_demand_kwh": round(p50_load, 3),
            "p90_ceiling_kwh": round(p90_load, 3),
            "battery_power_kw": battery_action_kw,
            "soc_pct": soc_pct,
            "mode": mode,
            "hourly_savings_ghs": round(baseline_cost - optimized_cost, 2),
        })

    daily_savings_ghs = round(total_baseline_cost_ghs - total_optimized_cost_ghs, 2)

    return {
        "daily_baseline_cost_ghs": round(total_baseline_cost_ghs, 2),
        "daily_optimized_cost_ghs": round(total_optimized_cost_ghs, 2),
        "projected_daily_savings_ghs": daily_savings_ghs,
        "projected_monthly_savings_ghs": round(daily_savings_ghs * 30.0, 2),
        "final_soc_pct": schedule[-1]["soc_pct"] if schedule else 0.0,
        "hourly_schedule": schedule,
    }
