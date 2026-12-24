import unittest
from src.calculator import HPPCalculationInput, calculate_hpp_and_bep, format_calculation_context

class TestCalculator(unittest.TestCase):
    def test_calculate_hpp_and_bep_standard(self):
        inp = HPPCalculationInput(
            product_name="Kopi Susu Gula Aren",
            raw_material_cost=500_000,
            direct_labor_cost=200_000,
            overhead_variable_cost=100_000,
            production_units=100,
            fixed_monthly_cost=1_200_000,
            selling_price_per_unit=18_000,
        )
        res = calculate_hpp_and_bep(inp)
        self.assertEqual(res.total_production_cost, 800_000)
        self.assertEqual(res.hpp_per_unit, 8_000)
        self.assertEqual(res.profit_per_unit, 10_000)
        self.assertEqual(res.profit_margin_percent, 55.56)
        self.assertEqual(res.bep_units, 120.0)
        self.assertEqual(res.bep_rupiah, 2_160_000.0)
        self.assertTrue(res.is_profitable_per_unit)

        context_str = format_calculation_context(res)
        self.assertIn("Kopi Susu Gula Aren", context_str)
        self.assertIn("8,000", context_str)
        self.assertIn("120.0 unit", context_str)

    def test_calculate_bep_when_selling_price_below_hpp(self):
        inp = HPPCalculationInput(
            product_name="Keripik Singkong",
            raw_material_cost=500_000,
            direct_labor_cost=100_000,
            overhead_variable_cost=0,
            production_units=100,
            fixed_monthly_cost=500_000,
            selling_price_per_unit=5_000,
        )
        res = calculate_hpp_and_bep(inp)
        self.assertEqual(res.hpp_per_unit, 6_000)
        self.assertFalse(res.is_profitable_per_unit)
        self.assertIsNone(res.bep_units)
        self.assertIsNone(res.bep_rupiah)
        self.assertEqual(res.profit_per_unit, -1_000)

        context_str = format_calculation_context(res)
        self.assertIn("TIDAK TERCAPAI", context_str)

    def test_revenue_uses_unrounded_break_even_units(self):
        data = HPPCalculationInput("Produk", 7000, 0, 0, 1, 10000, 10000)
        result = calculate_hpp_and_bep(data)
        self.assertEqual(result.bep_units, 3.33)
        self.assertEqual(result.bep_rupiah, 33333.33)

    def test_calculate_invalid_units(self):
        inp = HPPCalculationInput("Produk Gagal", 100_000, 0, 0, 0, 100_000, 10_000)
        with self.assertRaises(ValueError):
            calculate_hpp_and_bep(inp)

    def test_calculate_negative_cost(self):
        inp = HPPCalculationInput("Produk Minus", -10_000, 0, 0, 10, 100_000, 10_000)
        with self.assertRaises(ValueError):
            calculate_hpp_and_bep(inp)

if __name__ == "__main__":
    unittest.main()
