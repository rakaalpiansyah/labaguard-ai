from dataclasses import dataclass
from typing import Optional


@dataclass
class HPPCalculationInput:
    product_name: str
    raw_material_cost: float
    direct_labor_cost: float
    overhead_variable_cost: float
    production_units: int
    fixed_monthly_cost: float
    selling_price_per_unit: float


@dataclass
class HPPCalculationResult:
    product_name: str
    total_production_cost: float
    hpp_per_unit: float
    selling_price_per_unit: float
    profit_per_unit: float
    profit_margin_percent: float
    bep_units: Optional[float]
    bep_rupiah: Optional[float]
    is_profitable_per_unit: bool


def calculate_hpp_and_bep(data: HPPCalculationInput) -> HPPCalculationResult:
    if data.production_units <= 0:
        raise ValueError("Jumlah unit produksi harus lebih besar dari 0.")

    if (
        data.raw_material_cost < 0
        or data.direct_labor_cost < 0
        or data.overhead_variable_cost < 0
        or data.fixed_monthly_cost < 0
        or data.selling_price_per_unit < 0
    ):
        raise ValueError("Seluruh komponen biaya dan harga jual tidak boleh bernilai negatif.")

    total_production_cost = (
        data.raw_material_cost + data.direct_labor_cost + data.overhead_variable_cost
    )
    hpp_per_unit = total_production_cost / data.production_units
    profit_per_unit = data.selling_price_per_unit - hpp_per_unit

    if data.selling_price_per_unit > 0:
        profit_margin_percent = round(
            (profit_per_unit / data.selling_price_per_unit) * 100, 2
        )
    else:
        profit_margin_percent = 0.0

    is_profitable = profit_per_unit > 0

    if is_profitable:
        units = data.fixed_monthly_cost / profit_per_unit
        bep_units = round(units, 2)
        bep_rupiah = round(units * data.selling_price_per_unit, 2)
    else:
        bep_units = None
        bep_rupiah = None

    return HPPCalculationResult(
        product_name=data.product_name,
        total_production_cost=round(total_production_cost, 2),
        hpp_per_unit=round(hpp_per_unit, 2),
        selling_price_per_unit=round(data.selling_price_per_unit, 2),
        profit_per_unit=round(profit_per_unit, 2),
        profit_margin_percent=profit_margin_percent,
        bep_units=bep_units,
        bep_rupiah=bep_rupiah,
        is_profitable_per_unit=is_profitable,
    )


def format_calculation_context(result: HPPCalculationResult) -> str:
    status_str = (
        "MENGUNTUNGKAN (Harga jual di atas HPP)"
        if result.is_profitable_per_unit
        else "MERUGI (Harga jual di bawah atau sama dengan HPP)"
    )
    bep_str = (
        f"{result.bep_units:,.1f} unit / Rp{result.bep_rupiah:,.2f} per bulan"
        if result.bep_units is not None
        else "TIDAK TERCAPAI (Margin kontribusi minus/nol)"
    )

    return f"""=== RINGKASAN KALKULASI FINANSIAL UMKM ===
Nama Produk: {result.product_name}
Total Biaya Produksi: Rp{result.total_production_cost:,.2f}
HPP per Unit: Rp{result.hpp_per_unit:,.2f}
Harga Jual per Unit: Rp{result.selling_price_per_unit:,.2f}
Laba Bersih per Unit: Rp{result.profit_per_unit:,.2f}
Margin Keuntungan: {result.profit_margin_percent:.2f}%
Status Unit: {status_str}
Titik Impas (BEP Bulanan): {bep_str}
========================================="""
