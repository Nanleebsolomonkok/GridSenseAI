from core.optimizer import optimize_24h_battery_dispatch
from core.tariffs import calculate_tiered_bill_ghs

def test_lifeline_and_tiered_billing_boundaries():
    """Checks exact piecewise GHS billing math across residential & commercial bands."""
    lifeline = calculate_tiered_bill_ghs(50.0, customer_class="residential")
    assert lifeline["estimated_cost_ghs"] == round(50 * 0.68, 2)

    commercial = calculate_tiered_bill_ghs(400.0, customer_class="commercial")
    expected = round((300 * 1.65) + (100 * 1.90), 2)
    assert commercial["estimated_cost_ghs"] == expected

def test_battery_arbitrage_positive_savings_and_soc_safety():
    """Ensures ESS battery never violates [15%, 95%] SoC limits and produces net positive savings."""
    forecast_24h = [
        {"hour": h, "p10": 1.2, "p50": 2.5 if 18 <= h <= 22 else 1.0, "p90": 3.2 if 18 <= h <= 22 else 1.3}
        for h in range(24)
    ]
    result = optimize_24h_battery_dispatch(forecast_24h, battery_capacity_kwh=100.0, initial_soc_pct=68.0)

    assert result["projected_daily_savings_ghs"] > 0
    for step in result["hourly_schedule"]:
        assert 15.0 <= step["soc_pct"] <= 95.0
