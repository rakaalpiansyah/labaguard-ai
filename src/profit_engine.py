from dataclasses import dataclass
import math
from typing import Any, Dict, List, Literal, Optional


@dataclass
class MarketplaceProfitInput:
    """Input parameters for deterministic UMKM marketplace profit calculation."""

    product_name: str
    hpp_per_unit: float
    selling_price: float
    admin_pct: float = 0.0
    promo_pct: float = 0.0
    fixed_fee_per_order: float = 0.0
    seller_voucher_rupiah: float = 0.0
    apply_pph22_05_pct: bool = False
    target_margin_pct: float = 20.0
    fixed_monthly_cost: float = 0.0


@dataclass
class MarketplaceProfitResult:
    """Structured output of marketplace profit, breakeven, and discount limit analysis."""

    product_name: str
    hpp_per_unit: float
    selling_price: float
    effective_price: float
    marketplace_fee: float
    pph22_tax: float
    net_payout: float
    net_profit: float
    net_margin_pct: float
    min_breakeven_price: float
    recommended_price: Optional[float]
    max_safe_discount_pct: float
    bep_units_monthly: Optional[float]
    profit_status: Literal["PROFIT_AMAN", "PROFIT_TIPIS", "RUGI"]
    warnings: List[str]


CHANNEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "Langsung / WhatsApp": {
        "admin_pct": 0.0,
        "promo_pct": 0.0,
        "fixed_fee_per_order": 0.0,
        "apply_pph22_05_pct": False,
        "is_illustrative": True,
        "note": "Preset ilustratif penjualan langsung tanpa potongan marketplace; dapat diedit sesuai biaya aktual.",
    },
    "Marketplace Reguler": {
        "admin_pct": 6.5,
        "promo_pct": 0.0,
        "fixed_fee_per_order": 1250.0,
        "apply_pph22_05_pct": False,
        "is_illustrative": True,
        "note": "Preset ilustratif biaya marketplace reguler; dapat diedit sesuai kategori, platform, dan status PPh 22 aktual.",
    },
    "Marketplace + Program Promo": {
        "admin_pct": 8.0,
        "promo_pct": 4.5,
        "fixed_fee_per_order": 1250.0,
        "apply_pph22_05_pct": True,
        "is_illustrative": True,
        "note": "Preset ilustratif marketplace dengan program promo dan simulasi PPh Pasal 22 0,5% (PMK 37/2025); dapat diedit sesuai toko.",
    },
}


def _validate_inputs(data: MarketplaceProfitInput) -> None:
    numeric_fields = {
        "hpp_per_unit": data.hpp_per_unit,
        "selling_price": data.selling_price,
        "admin_pct": data.admin_pct,
        "promo_pct": data.promo_pct,
        "fixed_fee_per_order": data.fixed_fee_per_order,
        "seller_voucher_rupiah": data.seller_voucher_rupiah,
        "target_margin_pct": data.target_margin_pct,
        "fixed_monthly_cost": data.fixed_monthly_cost,
    }
    for field_name, value in numeric_fields.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(
                f"Parameter '{field_name}' harus berupa angka non-negatif yang valid."
            )


def calculate_marketplace_profit(
    data: MarketplaceProfitInput,
) -> MarketplaceProfitResult:
    """Compute exact marketplace payout, net profit, breakeven price, and safe discount."""
    _validate_inputs(data)

    effective_price = data.selling_price - data.seller_voucher_rupiah
    if effective_price <= 0:
        raise ValueError(
            "Harga jual efektif setelah dikurangi voucher penjual harus lebih besar dari Rp0."
        )

    pph22_pct = 0.5 if data.apply_pph22_05_pct else 0.0
    total_variable_pct = (data.admin_pct + data.promo_pct + pph22_pct) / 100.0
    if total_variable_pct >= 1.0:
        raise ValueError(
            "Total potongan persentase (admin + promo + PPh 22) tidak boleh mencapai atau melebihi 100%."
        )

    marketplace_fee = (
        effective_price * ((data.admin_pct + data.promo_pct) / 100.0)
        + data.fixed_fee_per_order
    )
    pph22_tax = effective_price * 0.005 if data.apply_pph22_05_pct else 0.0
    net_payout = effective_price - marketplace_fee - pph22_tax
    net_profit = net_payout - data.hpp_per_unit
    net_margin_pct = (net_profit / effective_price) * 100.0

    min_breakeven_price = (data.hpp_per_unit + data.fixed_fee_per_order) / (
        1.0 - total_variable_pct
    )

    warnings: List[str] = []
    target_denominator = 1.0 - total_variable_pct - (data.target_margin_pct / 100.0)
    if target_denominator > 0:
        recommended_price_raw: Optional[float] = (
            data.hpp_per_unit + data.fixed_fee_per_order
        ) / target_denominator
    else:
        recommended_price_raw = None
        warnings.append(
            "Target margin bersih tidak dapat dicapai pada tingkat potongan marketplace dan pajak saat ini."
        )

    if data.seller_voucher_rupiah == 0:
        max_safe_discount_raw = max(
            0.0, (1.0 - (min_breakeven_price / data.selling_price)) * 100.0
        )
    else:
        max_safe_discount_raw = max(
            0.0,
            ((effective_price - min_breakeven_price) / data.selling_price) * 100.0,
        )

    bep_units_raw: Optional[float] = (
        data.fixed_monthly_cost / net_profit if net_profit > 0 else None
    )

    if net_profit <= 0:
        profit_status: Literal["PROFIT_AMAN", "PROFIT_TIPIS", "RUGI"] = "RUGI"
        warnings.append(
            "Harga jual efektif saat ini menghasilkan rugi bersih per unit; naikkan harga atau kurangi potongan promo."
        )
    elif net_margin_pct < 10.0:
        profit_status = "PROFIT_TIPIS"
        warnings.append(
            "Margin bersih di bawah 10%; ruang diskon sangat terbatas dan rentan merugi saat ada biaya tambahan."
        )
    else:
        profit_status = "PROFIT_AMAN"

    return MarketplaceProfitResult(
        product_name=data.product_name,
        hpp_per_unit=round(data.hpp_per_unit, 2),
        selling_price=round(data.selling_price, 2),
        effective_price=round(effective_price, 2),
        marketplace_fee=round(marketplace_fee, 2),
        pph22_tax=round(pph22_tax, 2),
        net_payout=round(net_payout, 2),
        net_profit=round(net_profit, 2),
        net_margin_pct=round(net_margin_pct, 2),
        min_breakeven_price=round(min_breakeven_price, 2),
        recommended_price=(
            round(recommended_price_raw, 2)
            if recommended_price_raw is not None
            else None
        ),
        max_safe_discount_pct=round(max_safe_discount_raw, 2),
        bep_units_monthly=(
            round(bep_units_raw, 2) if bep_units_raw is not None else None
        ),
        profit_status=profit_status,
        warnings=warnings,
    )


def format_profit_context(result: MarketplaceProfitResult) -> str:
    """Format MarketplaceProfitResult into a readable text block for LLM and UI context."""
    rec_price_str = (
        f"Rp{result.recommended_price:,.2f}"
        if result.recommended_price is not None
        else "TIDAK TERCAPAI (Target margin terlalu tinggi terhadap total potongan)"
    )
    bep_str = (
        f"{result.bep_units_monthly:,.2f} unit per bulan"
        if result.bep_units_monthly is not None
        else "TIDAK TERCAPAI (Laba bersih per unit nol/negatif)"
    )
    warnings_str = (
        "\n".join(f"- {w}" for w in result.warnings)
        if result.warnings
        else "- Tidak ada peringatan."
    )

    return f"""=== SIMULASI PROFIT & HARGA ANTI-RUGI MARKETPLACE ===
Nama Produk: {result.product_name}
HPP per Unit: Rp{result.hpp_per_unit:,.2f}
Harga Jual Tampil: Rp{result.selling_price:,.2f}
Harga Efektif (Setelah Voucher): Rp{result.effective_price:,.2f}
Total Potongan Marketplace: Rp{result.marketplace_fee:,.2f}
PPh Pasal 22 (0,5%): Rp{result.pph22_tax:,.2f}
Penerimaan Bersih (Net Payout): Rp{result.net_payout:,.2f}
Laba Bersih per Unit: Rp{result.net_profit:,.2f}
Margin Bersih Efektif: {result.net_margin_pct:.2f}%
Status Margin: {result.profit_status}
Harga Minimal Anti-Rugi (Breakeven): Rp{result.min_breakeven_price:,.2f}
Harga Rekomendasi Target Margin: {rec_price_str}
Batas Diskon Aman Maksimal: {result.max_safe_discount_pct:.2f}%
Titik Impas (BEP Bulanan): {bep_str}
Peringatan:
{warnings_str}
===================================================="""
