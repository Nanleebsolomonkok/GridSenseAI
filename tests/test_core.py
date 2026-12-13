import unittest

from core.optimizer import get_hourly_tou_tariff_ghs, optimize_24h_battery_dispatch
from core.tariffs import calculate_tiered_bill_ghs
from core.telemetry_physics import compute_ac_power_metrics


class TestTariffs(unittest.TestCase):
    def test_commercial_tiers_and_clamping(self):
        self.assertEqual(calculate_tiered_bill_ghs(-10, "commercial")["estimated_cost_ghs"], 0.0)
        tier1 = calculate_tiered_bill_ghs(300, "commercial")
        self.assertAlmostEqual(tier1["estimated_cost_ghs"], 495.0, places=2)
        self.assertIn("Tier 1", tier1["tariff_band"])

        tier2 = calculate_tiered_bill_ghs(400, "commercial")
        self.assertAlmostEqual(tier2["estimated_cost_ghs"], 685.0, places=2)
        self.assertIn("Tier 2", tier2["tariff_band"])

    def test_residential_progressive_brackets(self):
        lifeline = calculate_tiered_bill_ghs(50, "residential")
        self.assertAlmostEqual(lifeline["estimated_cost_ghs"], 34.0, places=2)

        tier1 = calculate_tiered_bill_ghs(150, "residential")
        self.assertAlmostEqual(tier1["estimated_cost_ghs"], 50 * 0.68 + 100 * 1.48, places=2)

        tier2 = calculate_tiered_bill_ghs(350, "residential")
        self.assertAlmostEqual(tier2["estimated_cost_ghs"], 50 * 0.68 + 250 * 1.48 + 50 * 1.92, places=2)


class TestTelemetryPhysics(unittest.TestCase):
    def test_complex_power_triangle_and_voltage_sag(self):
        nominal = compute_ac_power_metrics(3.0, 4.0, 230.0)
        self.assertEqual(nominal["apparent_kva"], 5.0)
        self.assertEqual(nominal["power_factor"], 0.6)
        self.assertAlmostEqual(nominal["phase_angle_deg"], 53.1, places=1)
        self.assertEqual(nominal["voltage_status"], "Nominal")

        sag = compute_ac_power_metrics(0.0, 0.0, 200.0)
        self.assertEqual(sag["power_factor"], 1.0)
        self.assertEqual(sag["voltage_status"], "Sag Warning")


class TestOptimizer(unittest.TestCase):
    def _sample_forecast(self):
        return [
            {
                "hour": h,
                "p50": 5.0 if 18 <= h <= 22 else 2.0,
                "p90": 6.0 if 18 <= h <= 22 else 2.5,
            }
            for h in range(24)
        ]

    def test_tou_tariffs(self):
        self.assertEqual(get_hourly_tou_tariff_ghs(2), 0.85)
        self.assertEqual(get_hourly_tou_tariff_ghs(12), 1.45)
        self.assertEqual(get_hourly_tou_tariff_ghs(20), 1.90)
        self.assertEqual(get_hourly_tou_tariff_ghs(23), 1.15)

    def test_zero_capacity_battery_is_safe(self):
        res = optimize_24h_battery_dispatch(self._sample_forecast(), battery_capacity_kwh=0.0, initial_soc_pct=68.0)
        self.assertEqual(res["projected_daily_savings_ghs"], 0.0)
        self.assertEqual(res["final_soc_pct"], 0.0)
        self.assertEqual(len(res["hourly_schedule"]), 24)
        self.assertTrue(all(row["mode"] == "No ESS Capacity" for row in res["hourly_schedule"]))

    def test_soc_bounds_and_inverter_limit(self):
        res = optimize_24h_battery_dispatch(
            self._sample_forecast(),
            battery_capacity_kwh=100.0,
            initial_soc_pct=68.0,
            max_power_kw=3.0,
        )
        for row in res["hourly_schedule"]:
            self.assertGreaterEqual(row["soc_pct"], 15.0)
            self.assertLessEqual(row["soc_pct"], 95.0)
            self.assertLessEqual(abs(row["battery_power_kw"]), 3.0)
        self.assertGreater(res["projected_daily_savings_ghs"], 0.0)


if __name__ == "__main__":
    unittest.main()

