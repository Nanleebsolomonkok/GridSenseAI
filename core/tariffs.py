def calculate_tiered_bill_ghs(monthly_kwh: float, customer_class: str = "residential") -> dict:
    """
    Computes piecewise-linear tiered electricity cost in Ghana Cedis (GHS).
    Models progressive PURC/ECG tariff brackets where higher consumption enters costlier bands.
    """
    # Clamp energy at 0.0 so negative values can never produce negative bills
    kwh = max(0.0, float(monthly_kwh))

    if customer_class == "commercial":
        # Commercial tiered schedule (GHS per kWh)
        if kwh <= 300:
            cost = kwh * 1.65
            band = "PURC Commercial Tier 1 (0 - 300 kWh)"
        else:
            cost = (300 * 1.65) + ((kwh - 300) * 1.90)
            band = "PURC Commercial Tier 2 (> 300 kWh)"
    else:
        # Residential Lifeline vs. Standard Progressive Brackets
        if kwh <= 50:
            cost = kwh * 0.68
            band = "Lifeline Band (0 - 50 kWh)"
        elif kwh <= 300:
            cost = (50 * 0.68) + ((kwh - 50) * 1.48)
            band = "Residential Tier 1 (51 - 300 kWh)"
        else:
            cost = (50 * 0.68) + (250 * 1.48) + ((kwh - 300) * 1.92)
            band = "Residential Tier 2 (> 300 kWh)"

    return {
        "monthly_kwh": round(kwh, 2),
        "estimated_cost_ghs": round(cost, 2),
        "tariff_band": band,
    }
