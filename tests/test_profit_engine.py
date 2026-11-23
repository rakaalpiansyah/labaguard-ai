import json
import unittest
from pathlib import Path

from src.profit_engine import (
    CHANNEL_PRESETS,
    MarketplaceProfitInput,
    calculate_marketplace_profit,
    format_profit_context,
)


class TestProfitEngine(unittest.TestCase):
    def test_profitable_marketplace_with_pph22(self):
        inp = MarketplaceProfitInput(
            product_name="Sambal Roa Kemasan",
            hpp_per_unit=18_000,
            selling_price=40_000,
            admin_pct=8.0,
            promo_pct=4.5,
            fixed_fee_per_order=1_250,
            seller_voucher_rupiah=0,
            apply_pph22_05_pct=True,
            target_margin_pct=25.0,
            fixed_monthly_cost=1_500_000,
        )
        res = calculate_marketplace_profit(inp)
        self.assertEqual(res.effective_price, 40_000.0)
        self.assertEqual(res.marketplace_fee, 6_250.0)
        self.assertEqual(res.pph22_tax, 200.0)
        self.assertEqual(res.net_payout, 33_550.0)
        self.assertEqual(res.net_profit, 15_550.0)
        self.assertEqual(res.profit_status, "PROFIT_AMAN")
        self.assertAlmostEqual(res.min_breakeven_price, round(19_250 / 0.87, 2), places=2)
        self.assertAlmostEqual(res.bep_units_monthly, round(1_500_000 / 15_550, 2), places=2)
        self.assertIsNotNone(res.recommended_price)
        self.assertGreater(res.max_safe_discount_pct, 0.0)

        context = format_profit_context(res)
        self.assertIn("Sambal Roa Kemasan", context)
        self.assertIn("15,550.00", context)
        self.assertIn("PROFIT_AMAN", context)

    def test_loss_after_marketplace_cuts_and_voucher(self):
        inp = MarketplaceProfitInput(
            product_name="Kaos Polos",
            hpp_per_unit=35_000,
            selling_price=45_000,
            admin_pct=10.0,
            promo_pct=5.0,
            fixed_fee_per_order=1_500,
            seller_voucher_rupiah=5_000,
            apply_pph22_05_pct=True,
            target_margin_pct=20.0,
            fixed_monthly_cost=1_000_000,
        )
        res = calculate_marketplace_profit(inp)
        self.assertEqual(res.effective_price, 40_000.0)
        self.assertLess(res.net_profit, 0)
        self.assertEqual(res.profit_status, "RUGI")
        self.assertEqual(res.max_safe_discount_pct, 0.0)
        self.assertIsNone(res.bep_units_monthly)
        self.assertTrue(len(res.warnings) > 0)

        context = format_profit_context(res)
        self.assertIn("RUGI", context)

    def test_thin_profit_status(self):
        inp = MarketplaceProfitInput(
            product_name="Keripik Pisang",
            hpp_per_unit=17_500,
            selling_price=20_000,
            admin_pct=5.0,
            promo_pct=0.0,
            fixed_fee_per_order=0.0,
        )
        res = calculate_marketplace_profit(inp)
        self.assertEqual(res.net_profit, 1_500.0)
        self.assertEqual(res.net_margin_pct, 7.5)
        self.assertEqual(res.profit_status, "PROFIT_TIPIS")
        self.assertTrue(len(res.warnings) > 0)

    def test_margin_boundary_10_pct_is_profit_aman(self):
        inp = MarketplaceProfitInput(
            product_name="Keripik Pisang Batas Aman",
            hpp_per_unit=17_000,
            selling_price=20_000,
            admin_pct=5.0,
            promo_pct=0.0,
            fixed_fee_per_order=0.0,
        )
        res = calculate_marketplace_profit(inp)
        self.assertEqual(res.net_margin_pct, 10.0)
        self.assertEqual(res.profit_status, "PROFIT_AMAN")

    def test_review_focus_invalid_total_deduction_over_100_pct(self):
        inp = MarketplaceProfitInput(
            product_name="Produk Error",
            hpp_per_unit=10_000,
            selling_price=20_000,
            admin_pct=60.0,
            promo_pct=40.0,
            apply_pph22_05_pct=True,
        )
        with self.assertRaises(ValueError):
            calculate_marketplace_profit(inp)

    def test_review_focus_zero_effective_price_raises(self):
        inp = MarketplaceProfitInput(
            product_name="Gratis",
            hpp_per_unit=10_000,
            selling_price=15_000,
            seller_voucher_rupiah=15_000,
        )
        with self.assertRaises(ValueError):
            calculate_marketplace_profit(inp)

    def test_negative_inputs_raise_value_error(self):
        base = dict(
            product_name="Produk Uji",
            hpp_per_unit=10_000,
            selling_price=20_000,
        )
        numeric_fields = [
            "hpp_per_unit",
            "selling_price",
            "admin_pct",
            "promo_pct",
            "fixed_fee_per_order",
            "seller_voucher_rupiah",
            "target_margin_pct",
            "fixed_monthly_cost",
        ]
        for field in numeric_fields:
            kwargs = {**base, field: -1.0}
            with self.assertRaises(ValueError, msg=f"Expected ValueError for negative {field}"):
                calculate_marketplace_profit(MarketplaceProfitInput(**kwargs))

    def test_unachievable_target_margin_returns_none_with_warning(self):
        inp = MarketplaceProfitInput(
            product_name="Margin Mustahil",
            hpp_per_unit=10_000,
            selling_price=20_000,
            admin_pct=20.0,
            promo_pct=10.0,
            target_margin_pct=75.0,
        )
        res = calculate_marketplace_profit(inp)
        self.assertIsNone(res.recommended_price)
        self.assertTrue(len(res.warnings) > 0)

    def test_channel_presets_exist(self):
        self.assertGreaterEqual(len(CHANNEL_PRESETS), 3)
        self.assertIn("Langsung / WhatsApp", CHANNEL_PRESETS)
        self.assertIn("Marketplace Reguler", CHANNEL_PRESETS)
        self.assertIn("Marketplace + Program Promo", CHANNEL_PRESETS)
        for preset_name, preset in CHANNEL_PRESETS.items():
            self.assertIn("admin_pct", preset, msg=preset_name)
            self.assertIn("note", preset, msg=preset_name)

    def test_dataset_v2_simulasi_profit_cases_match_engine(self):
        dataset_path = Path(__file__).resolve().parent.parent / "data" / "eval_dataset_v2.json"
        data = json.loads(dataset_path.read_text(encoding="utf-8"))
        simulasi_items = [item for item in data if item.get("category") == "SIMULASI_PROFIT"]
        self.assertEqual(len(simulasi_items), 10)

        for item in simulasi_items:
            res = calculate_marketplace_profit(MarketplaceProfitInput(**item["calc_input"]))
            expected = item["expected_metrics"]
            self.assertLessEqual(
                abs(res.net_profit - expected["net_profit"]),
                0.05,
                msg=f"{item['id']} net_profit mismatch",
            )
            self.assertLessEqual(
                abs(res.min_breakeven_price - expected["min_breakeven_price"]),
                0.05,
                msg=f"{item['id']} min_breakeven_price mismatch",
            )
            self.assertLessEqual(
                abs(res.max_safe_discount_pct - expected["max_safe_discount_pct"]),
                0.05,
                msg=f"{item['id']} max_safe_discount_pct mismatch",
            )


if __name__ == "__main__":
    unittest.main()
