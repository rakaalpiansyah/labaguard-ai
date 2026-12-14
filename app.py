import hashlib
import html
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import streamlit as st

from src.agent import DEFAULT_MODEL_NAME, LabaGuardAgent, _select_relevant_chunks
from src.profit_engine import (
    CHANNEL_PRESETS,
    MarketplaceProfitInput,
    MarketplaceProfitResult,
    calculate_marketplace_profit,
    format_profit_context,
)
from src.rag_engine import HybridRAGRetriever


PROJECT_ROOT = Path(__file__).resolve().parent
KB_DIR = PROJECT_ROOT / "data" / "knowledge_base"
FAISS_INDEX_DIR = PROJECT_ROOT / "data" / "faiss_umkm_index"

SOURCE_DISPLAY_NAMES: Dict[str, str] = {
    "01_panduan_nib_oss.md": "Panduan NIB & OSS Berbasis Risiko (PP 5/2021 & PP 7/2021)",
    "02_sertifikasi_halal_bpjph.md": "Panduan Sertifikasi Halal BPJPH & SEHATI",
    "03_izin_edar_spp_irt.md": "Panduan Izin Edar Pangan SPP-IRT (BPOM)",
    "04_pajak_umkm_pp20_2026_pmk37_2025.md": "Panduan Pajak UMKM (PP 20/2026 & PMK 37/2025)",
    "05_strategi_hpp_margin_marketplace.md": "Panduan HPP, Margin Marketplace, & BEP",
}


def _format_source_label(source_file: str) -> str:
    cleaned = str(source_file or "").strip()
    if not cleaned:
        return "Dokumen Referensi"
    return SOURCE_DISPLAY_NAMES.get(cleaned, cleaned)

QUICK_PROMPTS: List[Tuple[str, str]] = [
    (
        "Simulasi Profit Marketplace",
        "Tolong hitung laba bersih, potongan marketplace, harga jual minimal anti-rugi, "
        "dan batas diskon aman untuk Sambal Roa Kemasan dengan HPP Rp18.000, harga jual Rp40.000, "
        "admin 8%, promo 4,5%, biaya tetap Rp1.250 per order, dan PPh 22 0,5%.",
    ),
    (
        "PMK 37/2025 & Bebas PPh 22",
        "Bagaimana ketentuan pemotongan PPh Pasal 22 sebesar 0,5% di marketplace menurut PMK Nomor 37 Tahun 2025, "
        "dan bagaimana cara UMKM beromzet di bawah Rp500 juta agar bebas potong?",
    ),
    (
        "PP 20/2026: OP vs CV/PT",
        "Apa perbedaan aturan PPh Final 0,5% pada PP Nomor 20 Tahun 2026 antara Wajib Pajak Orang Pribadi "
        "dan PT Perorangan dibandingkan CV atau PT biasa baru?",
    ),
    (
        "Izin Dasar & Halal SEHATI",
        "Apa saja syarat izin dasar usaha mikro seperti NIB OSS dan SPP-IRT, serta bagaimana alur "
        "sertifikasi halal gratis jalur SEHATI BPJPH untuk produk pangan UMKM?",
    ),
]

DEFAULT_PRESET_NAME = "Marketplace + Program Promo"


def load_env_file(env_paths: List[Path]) -> None:
    """Load .env files into os.environ without overriding existing environment variables."""
    if os.environ.get("LABAGUARD_SKIP_DOTENV") == "1":
        return

    try:
        from dotenv import load_dotenv

        for env_path in env_paths:
            if env_path.exists():
                load_dotenv(dotenv_path=env_path, override=False)
    except ImportError:
        pass

    for env_path in env_paths:
        if not env_path.exists():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            key_clean = key.strip()
            val_clean = value.strip().strip('"').strip("'")
            if key_clean and key_clean not in os.environ:
                os.environ[key_clean] = val_clean


def format_idr(amount: float, force_decimals: bool = False) -> str:
    """Format Rupiah amounts with Indonesian dot thousand separators."""
    sign = "-" if amount < 0 else ""
    abs_val = abs(amount)
    has_fraction = abs(abs_val - round(abs_val)) >= 0.01
    decimals = 2 if (force_decimals or has_fraction) else 0
    formatted = f"{abs_val:,.{decimals}f}"
    # Swap US grouping/decimal punctuation into Indonesian format via sentinel
    formatted = formatted.replace(",", "__THOUSAND__").replace(".", ",").replace("__THOUSAND__", ".")
    return f"{sign}Rp {formatted}"


def format_pct(value: float) -> str:
    """Format percentage using Indonesian comma decimal separator."""
    return f"{value:.2f}%".replace(".", ",")


def _key_digest(api_key: str) -> str:
    if not api_key:
        return "no_key"
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]


def _get_session_retriever(api_key: str) -> HybridRAGRetriever:
    """Keep a per-session retriever so user PDF uploads stay isolated and rebuild cleanly on key change."""
    target_digest = _key_digest(api_key)
    current_digest = st.session_state.get("retriever_key_digest")
    retriever = st.session_state.get("retriever_instance")

    if retriever is None or current_digest != target_digest:
        retriever = HybridRAGRetriever(
            kb_dir=KB_DIR,
            index_dir=FAISS_INDEX_DIR,
            api_key=api_key or None,
            prefer_faiss=True,
        )
        st.session_state["retriever_instance"] = retriever
        st.session_state["retriever_key_digest"] = target_digest
        st.session_state["pdf_ingest_results"] = {}

    return retriever


def _init_session_state() -> None:
    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []
    if "pdf_ingest_results" not in st.session_state:
        st.session_state["pdf_ingest_results"] = {}

    default_preset = CHANNEL_PRESETS.get(
        DEFAULT_PRESET_NAME,
        next(iter(CHANNEL_PRESETS.values())),
    )
    st.session_state.setdefault("sim_channel_preset", DEFAULT_PRESET_NAME)
    st.session_state.setdefault("sim_product_name", "Sambal Roa Kemasan 150g")
    st.session_state.setdefault("sim_hpp", 18000.0)
    st.session_state.setdefault("sim_selling_price", 40000.0)
    st.session_state.setdefault("sim_admin_pct", float(default_preset["admin_pct"]))
    st.session_state.setdefault("sim_promo_pct", float(default_preset["promo_pct"]))
    st.session_state.setdefault("sim_fixed_fee", float(default_preset["fixed_fee_per_order"]))
    st.session_state.setdefault("sim_voucher", 0.0)
    st.session_state.setdefault("sim_omzet_stmt", False)
    st.session_state.setdefault("sim_apply_pph22", bool(default_preset["apply_pph22_05_pct"]))
    st.session_state.setdefault("sim_target_margin", 25.0)
    st.session_state.setdefault("sim_fixed_monthly", 1500000.0)
    st.session_state.setdefault("sim_ai_analysis", None)


def _apply_channel_preset() -> None:
    preset_name = st.session_state.get("sim_channel_preset", DEFAULT_PRESET_NAME)
    preset = CHANNEL_PRESETS.get(preset_name)
    if not preset:
        return
    st.session_state["sim_admin_pct"] = float(preset["admin_pct"])
    st.session_state["sim_promo_pct"] = float(preset["promo_pct"])
    st.session_state["sim_fixed_fee"] = float(preset["fixed_fee_per_order"])
    st.session_state["sim_omzet_stmt"] = False
    st.session_state["sim_apply_pph22"] = bool(preset["apply_pph22_05_pct"])


def _on_omzet_stmt_change() -> None:
    if st.session_state.get("sim_omzet_stmt"):
        st.session_state["sim_apply_pph22"] = False


def build_waterfall_figure(
    result: MarketplaceProfitResult,
    seller_voucher_rupiah: float = 0.0,
) -> plt.Figure:
    """Build a DESIGN.md-aligned Matplotlib waterfall chart showing unit price breakdown."""
    labels: List[str] = []
    values: List[float] = []
    bottoms: List[float] = []
    colors: List[str] = []
    step_texts: List[str] = []

    if seller_voucher_rupiah > 0:
        labels.append("Harga\nJual")
        values.append(result.selling_price)
        bottoms.append(0.0)
        colors.append("#0F5132")
        step_texts.append(format_idr(result.selling_price))

        labels.append("Voucher\nPenjual")
        values.append(seller_voucher_rupiah)
        bottoms.append(result.effective_price)
        colors.append("#D97706")
        step_texts.append(f"-{format_idr(seller_voucher_rupiah)}")
    else:
        labels.append("Harga\nEfektif")
        values.append(result.effective_price)
        bottoms.append(0.0)
        colors.append("#0F5132")
        step_texts.append(format_idr(result.effective_price))

    running = result.effective_price

    deductions = [
        ("Potongan\nKanal", result.marketplace_fee, "#D97706"),
        ("PPh 22\n(0,5%)", result.pph22_tax, "#64748B"),
        ("HPP\nProduk", result.hpp_per_unit, "#475551"),
    ]
    for label, amount, color in deductions:
        new_running = running - amount
        labels.append(label)
        values.append(amount)
        bottoms.append(min(running, new_running))
        colors.append(color)
        step_texts.append(f"-{format_idr(amount)}" if amount > 0 else "Rp 0")
        running = new_running

    final_color = "#047857" if result.net_profit > 0 else "#B91C1C"
    labels.append("Laba\nBersih" if result.net_profit >= 0 else "Rugi\nBersih")
    values.append(abs(result.net_profit))
    bottoms.append(0.0 if result.net_profit >= 0 else result.net_profit)
    colors.append(final_color)
    step_texts.append(format_idr(result.net_profit))

    fig, ax = plt.subplots(figsize=(7.6, 4.2), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color="#CBD5E1", alpha=0.65)

    x_pos = list(range(len(labels)))
    ax.bar(
        x_pos,
        values,
        bottom=bottoms,
        width=0.58,
        color=colors,
        edgecolor="#14221F",
        linewidth=0.6,
        zorder=3,
    )

    ax.axhline(0.0, color="#14221F", linewidth=1.0, zorder=2)

    # Connector lines tracing cumulative payout levels across steps
    cum_levels: List[float] = []
    if seller_voucher_rupiah > 0:
        cum_levels = [
            result.selling_price,
            result.effective_price,
            result.effective_price - result.marketplace_fee,
            result.effective_price - result.marketplace_fee - result.pph22_tax,
            result.net_profit,
        ]
    else:
        cum_levels = [
            result.effective_price,
            result.effective_price - result.marketplace_fee,
            result.effective_price - result.marketplace_fee - result.pph22_tax,
            result.net_profit,
        ]
    for idx in range(len(cum_levels)):
        ax.plot(
            [idx + 0.29, idx + 0.71],
            [cum_levels[idx], cum_levels[idx]],
            color="#64748B",
            linestyle=":",
            linewidth=1.0,
            zorder=2,
        )

    tops = [b + v for b, v in zip(bottoms, values)]
    lows = bottoms
    y_max = max(max(tops), 1000.0)
    y_min = min(min(lows), 0.0)
    span = max(y_max - y_min, 1000.0)
    y_lower = 0.0 if y_min >= 0.0 else y_min - span * 0.18
    ax.set_ylim(y_lower, y_max + span * 0.18)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _pos: format_idr(val)))

    for idx, (top_y, low_y, txt) in enumerate(zip(tops, lows, step_texts)):
        is_final_loss = idx == len(labels) - 1 and result.net_profit < 0
        y_anchor = low_y - span * 0.03 if is_final_loss else top_y + span * 0.03
        va = "top" if is_final_loss else "bottom"
        ax.text(
            idx,
            y_anchor,
            txt,
            ha="center",
            va=va,
            fontsize=8.8,
            fontweight="bold" if idx in (0, len(labels) - 1) else "normal",
            color="#B91C1C" if is_final_loss else "#14221F",
            zorder=4,
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=9.2, color="#14221F")
    ax.tick_params(axis="y", colors="#475551", labelsize=8.8)
    ax.set_ylabel("Nominal (Rp)", fontsize=9.5, color="#14221F", labelpad=6)
    ax.set_title(
        "Alokasi Harga Jual menjadi Potongan, HPP, dan Laba Bersih per Unit",
        fontsize=11,
        fontweight="bold",
        color="#14221F",
        loc="left",
        pad=14,
    )
    fig.tight_layout()
    return fig


def _render_styles() -> None:
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
    color-scheme: light;
    --bg-canvas: #FBF9F5;
    --bg-surface: #FFFFFF;
    --bg-sidebar: #F4F0E8;
    --bg-muted: #F3EFE6;
    --border-subtle: #E2DDD5;
    --border-control: #737B76;
    --text-primary: #14221F;
    --text-secondary: #475551;
    --accent-primary: #0F5132;
    --accent-primary-hover: #0B3D26;
    --status-safe-fg: #047857;
    --status-safe-bg: #ECFDF5;
    --status-warn-fg: #B45309;
    --status-warn-bg: #FFFBEB;
    --status-danger-fg: #B91C1C;
    --status-danger-bg: #FEF2F2;
    --font-sans: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    --font-mono: "IBM Plex Mono", "Consolas", monospace;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background-color: var(--bg-canvas) !important;
    color: var(--text-primary) !important;
    max-width: 100%;
    overflow-x: clip;
}

.stApp,
.stApp p,
.stApp li,
.stApp label,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp input,
.stApp textarea,
.stApp select,
.stApp button,
[data-testid="stMarkdownContainer"] {
    font-family: var(--font-sans) !important;
    color: var(--text-primary);
}

.stApp code,
.stApp pre,
.mono-num,
.metric-card-val {
    font-family: var(--font-mono) !important;
    font-variant-numeric: tabular-nums;
}

[data-testid="stHeader"] {
    background-color: var(--bg-canvas) !important;
    border-bottom: 1px solid var(--border-subtle);
}
[data-testid="stHeader"] button,
[data-testid="stHeader"] svg,
[data-testid="stHeader"] [data-testid="stIconMaterial"],
[data-testid="stExpandSidebarButton"],
[data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"],
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"],
[data-testid="collapsedControl"] button,
[data-testid="collapsedControl"] svg {
    color: var(--text-primary) !important;
}

[data-testid="stSidebar"] {
    background-color: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border-subtle) !important;
    color: var(--text-primary) !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] span:not([data-testid="stIconMaterial"]) {
    color: var(--text-primary) !important;
}

[data-testid="stBottom"],
[data-testid="stBottom"] > div {
    background-color: var(--bg-canvas) !important;
}

.main .block-container {
    max-width: 1120px;
    padding: 1.5rem 1.5rem 3.5rem;
}

/* Keyboard accessibility focus indicator (WCAG >= 3:1) */
button:focus-visible,
input:focus-visible,
textarea:focus-visible,
select:focus-visible,
a:focus-visible,
summary:focus-visible,
[role="tab"]:focus-visible,
[role="button"]:focus-visible,
[tabindex]:focus-visible {
    outline: 2px solid var(--accent-primary) !important;
    outline-offset: 2px !important;
    box-shadow: none !important;
}

/* App header */
.app-masthead {
    border-bottom: 2px solid var(--accent-primary);
    padding-bottom: 0.85rem;
    margin-bottom: 1.15rem;
}
.app-title {
    font-size: 1.75rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.25;
    margin: 0 0 0.3rem 0;
}
.app-subtitle {
    font-size: 0.96rem;
    color: var(--text-secondary);
    line-height: 1.55;
    margin: 0;
}

/* Tabs */
[data-baseweb="tab-list"] {
    gap: 0.5rem;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 1rem;
}
[data-baseweb="tab"] {
    min-height: 44px;
    padding: 0.55rem 1rem !important;
    background-color: transparent !important;
    color: var(--text-secondary) !important;
    border-bottom: 2px solid transparent !important;
    font-weight: 500;
    transition: color 150ms ease, border-color 150ms ease, background-color 150ms ease;
}
[data-baseweb="tab"]:hover {
    color: var(--text-primary) !important;
    background-color: var(--bg-muted) !important;
}
[data-baseweb="tab"][aria-selected="true"] {
    color: var(--accent-primary) !important;
    border-bottom: 2px solid var(--accent-primary) !important;
    font-weight: 700 !important;
}

/* Buttons */
[data-testid="stBaseButton-secondary"] {
    background-color: var(--bg-surface) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-control) !important;
    border-radius: 6px !important;
    min-height: 44px !important;
    font-weight: 500 !important;
    transition: background-color 150ms ease, border-color 150ms ease;
}
[data-testid="stBaseButton-secondary"]:hover {
    background-color: var(--bg-muted) !important;
    border-color: var(--accent-primary) !important;
}
[data-testid="stBaseButton-primary"] {
    background-color: var(--accent-primary) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--accent-primary) !important;
    border-radius: 6px !important;
    min-height: 44px !important;
    font-weight: 600 !important;
    transition: background-color 150ms ease;
}
[data-testid="stBaseButton-primary"]:hover {
    background-color: var(--accent-primary-hover) !important;
    border-color: var(--accent-primary-hover) !important;
}
[data-testid="stBaseButton-primary"] p {
    color: #FFFFFF !important;
}

/* Form controls */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stChatInput"] textarea,
[data-baseweb="select"] > div {
    background-color: var(--bg-surface) !important;
    color: var(--text-primary) !important;
    border-color: var(--border-control) !important;
    border-radius: 6px !important;
}
[data-testid="stTextInput"] input::placeholder,
[data-testid="stNumberInput"] input::placeholder,
[data-testid="stChatInput"] textarea::placeholder {
    color: var(--text-secondary) !important;
    opacity: 1 !important;
}
[data-testid="stChatInput"] > div,
[data-testid="stNumberInput"] > div > div,
[data-testid="stNumberInput"] button {
    background-color: var(--bg-surface) !important;
    color: var(--text-primary) !important;
    border-color: var(--border-control) !important;
}
[data-testid="stChatInputSubmitButton"] {
    color: var(--accent-primary) !important;
}
[data-baseweb="select"] svg,
[data-baseweb="select"] span,
[data-baseweb="popover"],
[data-baseweb="menu"],
[role="listbox"],
[role="option"] {
    background-color: var(--bg-surface) !important;
    color: var(--text-primary) !important;
}
[role="option"]:hover {
    background-color: #F2EFE9 !important;
    color: #14221F !important;
}
[role="option"][aria-selected="true"] {
    background-color: #ECFDF5 !important;
    color: #14221F !important;
    font-weight: 600 !important;
}
[data-testid="stFileUploaderDropzone"] {
    background-color: var(--bg-surface) !important;
    color: var(--text-primary) !important;
    border: 1px dashed var(--border-control) !important;
    border-radius: 8px !important;
}
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] div,
[data-testid="stFileUploaderDropzone"] small {
    color: var(--text-primary) !important;
}
[data-testid="stCheckbox"] label p {
    white-space: normal !important;
    line-height: 1.45 !important;
    color: var(--text-primary) !important;
}

[data-testid="stCaptionContainer"] p,
.caption-muted {
    color: var(--text-secondary) !important;
    font-size: 0.84rem !important;
    line-height: 1.5;
}

/* Cards & status containers */
.surface-card {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.85rem;
}

.empty-state-box {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-left: 3px solid var(--accent-primary);
    border-radius: 8px;
    padding: 1.15rem 1.25rem;
    margin: 0.75rem 0 1rem 0;
}
.empty-state-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 0 0 0.45rem 0;
}
.empty-state-body {
    font-size: 0.94rem;
    color: var(--text-secondary);
    line-height: 1.6;
    margin: 0;
}

.status-banner {
    border-radius: 8px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.9rem;
    border: 1px solid;
}
.status-banner-safe {
    background-color: var(--status-safe-bg);
    border-color: var(--status-safe-fg);
    color: var(--status-safe-fg);
}
.status-banner-warn {
    background-color: var(--status-warn-bg);
    border-color: var(--status-warn-fg);
    color: var(--status-warn-fg);
}
.status-banner-danger {
    background-color: var(--status-danger-bg);
    border-color: var(--status-danger-fg);
    color: var(--status-danger-fg);
}
.status-banner-tag {
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    margin-bottom: 0.35rem;
}
.status-banner-main {
    font-size: 1.35rem;
    font-weight: 700;
    line-height: 1.3;
    margin-bottom: 0.25rem;
}
.status-banner-sub {
    font-size: 0.9rem;
    line-height: 1.45;
    color: var(--text-primary);
}

.metric-card {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.75rem;
}
.metric-card-label {
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--text-secondary);
    margin-bottom: 0.3rem;
}
.metric-card-val {
    font-size: clamp(1.05rem, 1.4vw, 1.3rem);
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.25;
}

[data-testid="stChatMessage"] {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.6rem;
    line-height: 1.6;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    border-left: 3px solid var(--accent-primary);
}
[data-testid="stExpander"] {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle) !important;
    border-radius: 8px !important;
}
[data-testid="stExpander"] summary {
    min-height: 44px;
    color: var(--text-primary) !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] li,
[data-testid="stAlert"] span:not([data-testid="stIconMaterial"]) {
    color: var(--text-primary) !important;
}

.breakdown-table {
    width: 100%;
    border-collapse: collapse;
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    margin: 0.65rem 0 0.9rem 0;
    font-size: 0.9rem;
}
.breakdown-table th,
.breakdown-table td {
    padding: 0.55rem 0.75rem;
    border-bottom: 1px solid var(--border-subtle);
    color: var(--text-primary);
    vertical-align: top;
}
.breakdown-table th {
    background-color: var(--bg-muted);
    font-weight: 600;
    text-align: left;
}
.breakdown-table th.num-col,
.breakdown-table td.num-col {
    text-align: right;
    white-space: nowrap;
}
.breakdown-table tr.row-highlight td {
    font-weight: 700;
    background-color: #F7F4EC;
}
.breakdown-table tr:last-child td {
    border-bottom: none;
}

.citation-box {
    background-color: var(--bg-canvas);
    border: 1px solid var(--border-subtle);
    border-left: 3px solid var(--accent-primary);
    border-radius: 6px;
    padding: 0.75rem 0.95rem;
    margin-bottom: 0.65rem;
    font-size: 0.88rem;
    line-height: 1.55;
    overflow-wrap: anywhere;
}

.trace-box {
    background-color: var(--bg-canvas);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 0.75rem 0.95rem;
    margin-bottom: 0.65rem;
    font-size: 0.86rem;
    line-height: 1.5;
    overflow-wrap: anywhere;
}
.trace-box pre {
    white-space: pre-wrap;
    word-break: break-word;
    overflow-x: auto;
}

.sidebar-status-box {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 0.65rem 0.8rem;
    margin-bottom: 0.75rem;
    font-size: 0.85rem;
    line-height: 1.45;
}

/* Tablet and small laptop breakpoint */
@media (max-width: 960px) {
    .main .block-container {
        padding: 1.2rem 1rem 3rem;
    }
    [data-baseweb="tab-list"] {
        flex-wrap: wrap;
        gap: 0.35rem;
    }
}

/* Mobile breakpoint */
@media (max-width: 768px) {
    .main .block-container {
        padding: 0.85rem 0.75rem 3rem;
    }
    .app-title {
        font-size: 1.4rem;
    }
    .metric-card-val {
        font-size: 1.12rem;
    }
    .breakdown-table {
        font-size: 0.85rem;
    }
    .breakdown-table th,
    .breakdown-table td {
        padding: 0.5rem 0.55rem;
    }
    [data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
        gap: 0.65rem !important;
    }
    [data-testid="stColumn"] {
        width: 100% !important;
        min-width: 0 !important;
        flex: 1 1 100% !important;
    }
    [data-baseweb="tab"],
    [data-baseweb="select"] > div,
    button,
    input,
    select,
    textarea,
    summary,
    [data-testid="stRadio"] label,
    [data-testid="stCheckbox"] label,
    [data-testid="stBaseButton-secondary"],
    [data-testid="stBaseButton-primary"] {
        min-height: 44px !important;
    }
}
</style>
""",
        unsafe_allow_html=True,
    )


def _render_sidebar(retriever: HybridRAGRetriever) -> None:
    with st.sidebar:
        st.markdown("### LabaGuard UMKM")
        st.caption(
            "Asisten konsultasi regulasi usaha dan simulator perhitungan profit anti-rugi untuk pelaku UMKM."
        )
        st.divider()

        st.markdown("#### Cakupan Layanan")
        st.markdown(
            '<div class="sidebar-status-box">'
            "<strong>Topik yang dapat dibantu:</strong><br>"
            "• Hitung laba bersih, potongan admin, & batas diskon aman<br>"
            "• Aturan pajak UMKM (PMK 37/2025 & PP 20/2026)<br>"
            "• Panduan NIB OSS, Sertifikasi Halal BPJPH, & SPP-IRT"
            "</div>",
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown("#### Dokumen Toko & Regulasi (PDF)")
        uploaded_pdf = st.file_uploader(
            "Unggah Dokumen PDF",
            type=["pdf"],
            key="pdf_uploader",
            help="Unggah PDF daftar tarif marketplace, SOP, atau aturan usaha agar asisten dapat merujuk dokumen toko Anda.",
        )
        if uploaded_pdf is not None:
            raw_bytes = uploaded_pdf.getvalue()
            file_sig = (
                uploaded_pdf.name,
                len(raw_bytes),
                hashlib.sha256(raw_bytes).hexdigest()[:12],
            )
            ingest_log: Dict[Any, Dict[str, Any]] = st.session_state["pdf_ingest_results"]
            if file_sig not in ingest_log:
                safe_name = Path(uploaded_pdf.name).name or "dokumen_toko.pdf"
                try:
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        temp_path = Path(tmp_dir) / safe_name
                        temp_path.write_bytes(raw_bytes)
                        retriever.add_pdf(temp_path)
                    ingest_log[file_sig] = {
                        "status": "ok",
                        "name": safe_name,
                    }
                except ValueError as exc:
                    ingest_log[file_sig] = {
                        "status": "error",
                        "name": safe_name,
                        "message": str(exc),
                    }
                except Exception:
                    ingest_log[file_sig] = {
                        "status": "error",
                        "name": safe_name,
                        "message": "Dokumen PDF tidak dapat dibaca. Pastikan PDF berisi teks, bukan hasil pindai gambar.",
                    }

            outcome = ingest_log[file_sig]
            if outcome["status"] == "ok":
                st.success(
                    f"{outcome['name']} berhasil dimuat dan siap dirujuk dalam konsultasi."
                )
            else:
                st.error(f"{outcome['name']}: {outcome['message']}")

        ingested_ok = [
            v for v in st.session_state.get("pdf_ingest_results", {}).values() if v.get("status") == "ok"
        ]
        if ingested_ok:
            st.caption(
                "Dokumen toko aktif: "
                + ", ".join(item["name"] for item in ingested_ok)
            )

        st.divider()
        if st.button("Mulai Percakapan Baru", key="reset_chat_btn", width="stretch"):
            st.session_state["chat_messages"] = []
            st.rerun()


def _render_citations_expander(
    chunks: List[Dict[str, Any]],
    citations: List[str],
) -> None:
    seen_chunks = set()
    clean_chunks: List[Dict[str, Any]] = []
    for chunk in chunks:
        label = _format_source_label(str(chunk.get("source_file", "")))
        sec = str(chunk.get("section_title", "Umum")).strip()
        key = (label, sec)
        if key not in seen_chunks:
            seen_chunks.add(key)
            clean_chunks.append({"label": label, "section": sec, "content": str(chunk.get("content", ""))})

    url_citations = [
        str(cit).strip()
        for cit in citations
        if str(cit).strip().startswith(("http://", "https://"))
    ]
    total_items = len(clean_chunks) + len(url_citations)
    if total_items == 0:
        return

    with st.expander(f"Sumber Rujukan ({total_items})"):
        for item in clean_chunks:
            label_safe = html.escape(item["label"])
            sec_safe = html.escape(item["section"])
            excerpt_raw = item["content"].strip()
            excerpt_short = excerpt_raw[:320] + ("..." if len(excerpt_raw) > 320 else "")
            excerpt_safe = html.escape(excerpt_short)
            st.markdown(
                f'<div class="citation-box">'
                f"<strong>{label_safe}</strong> | Bagian: <em>{sec_safe}</em><br>"
                f'<div style="margin-top:0.35rem; color:#475551;">{excerpt_safe}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        if url_citations:
            st.markdown("**Tautan Resmi Terkait:**")
            for url in url_citations:
                st.markdown(f"- [{url}]({url})")


def _render_single_chat_message(msg: Dict[str, Any]) -> None:
    role = msg.get("role", "assistant")
    with st.chat_message(role):
        if role == "assistant":
            if msg.get("warning"):
                st.warning(msg["warning"])
            if msg.get("error"):
                st.error(
                    "Maaf, layanan konsultasi AI sedang mengalami kendala sementara. "
                    "Silakan coba beberapa saat lagi atau gunakan Simulator Harga & Anti-Rugi."
                )
            st.markdown(msg.get("content", ""))
            _render_citations_expander(
                msg.get("retrieved_chunks", []),
                msg.get("citations", []),
            )
        else:
            st.markdown(msg.get("content", ""))


def _render_chat_tab(
    retriever: HybridRAGRetriever,
    gemini_api_key: str,
    serpapi_key: str,
) -> None:
    st.markdown("### Konsultasi AI UMKM")
    st.caption(
        "Tanyakan perizinan usaha (NIB OSS, Halal BPJPH, SPP-IRT), aturan pajak terbaru "
        "(PMK 37/2025 dan PP 20/2026), isi dokumen PDF toko Anda, atau hitungan harga aman."
    )

    st.markdown("**Pertanyaan Cepat Siap Pakai**")
    qp_row1 = st.columns(2)
    qp_row2 = st.columns(2)
    qp_slots = [qp_row1[0], qp_row1[1], qp_row2[0], qp_row2[1]]

    triggered_prompt: Optional[str] = None
    for idx, (label, prompt_text) in enumerate(QUICK_PROMPTS):
        with qp_slots[idx]:
            if st.button(label, key=f"quick_prompt_{idx + 1}", width="stretch"):
                triggered_prompt = prompt_text

    # Create chat feed container before st.chat_input so messages and empty state render above the input box
    chat_container = st.container()
    chat_input_val = st.chat_input(
        "Tanyakan aturan pajak UMKM, NIB, halal SEHATI, dokumen toko, atau simulasi harga aman...",
        key="main_chat_input",
    )
    active_query = chat_input_val or triggered_prompt

    with chat_container:
        if active_query and active_query.strip():
            clean_query = active_query.strip()
            history_payload = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state["chat_messages"]
                if m.get("role") in ("user", "assistant") and m.get("content")
            ]
            st.session_state["chat_messages"].append({"role": "user", "content": clean_query})

            for msg in st.session_state["chat_messages"]:
                _render_single_chat_message(msg)

            if not gemini_api_key:
                retrieved_local = _select_relevant_chunks(retriever.retrieve(clean_query, top_k=3))
                local_chunks_payload = [
                    {
                        "source_file": c.source_file,
                        "section_title": c.section_title,
                        "content": c.content,
                    }
                    for c in retrieved_local
                ]
                fallback_msg = (
                    "Layanan konsultasi AI sedang tidak aktif sementara. "
                    + (
                        "Berikut cuplikan dokumen panduan resmi yang relevan dengan pertanyaan Anda:"
                        if local_chunks_payload
                        else "Anda tetap dapat menggunakan tab Simulator Harga & Anti-Rugi secara penuh."
                    )
                )
                assistant_msg: Dict[str, Any] = {
                    "role": "assistant",
                    "content": fallback_msg,
                    "retrieved_chunks": local_chunks_payload,
                    "citations": [],
                    "warning": "Layanan AI belum aktif pada server saat ini. Simulator Harga & Anti-Rugi tetap tersedia penuh.",
                    "error": None,
                }
            else:
                agent = LabaGuardAgent(
                    retriever=retriever,
                    api_key=gemini_api_key,
                    model_name=DEFAULT_MODEL_NAME,
                    provider="gemini",
                    serpapi_key=serpapi_key or None,
                )
                with st.spinner("Menyiapkan jawaban..."):
                    resp = agent.ask(
                        clean_query,
                        chat_history=history_payload,
                        mode="auto",
                        top_k=3,
                    )

                chunks_payload = [
                    {
                        "source_file": c.source_file,
                        "section_title": c.section_title,
                        "content": c.content,
                    }
                    for c in resp.retrieved_chunks
                ]
                assistant_msg = {
                    "role": "assistant",
                    "content": resp.answer,
                    "retrieved_chunks": chunks_payload,
                    "citations": resp.citations,
                    "warning": None,
                    "error": resp.error,
                }

            st.session_state["chat_messages"].append(assistant_msg)
            _render_single_chat_message(assistant_msg)
            return

        messages = st.session_state.get("chat_messages", [])
        if not messages:
            st.markdown(
                '<div class="empty-state-box">'
                '<div class="empty-state-title">Siap Membantu Bisnis UMKM Anda</div>'
                '<p class="empty-state-body">'
                "Pilih salah satu topik cepat di atas atau tulis pertanyaan Anda pada kolom di bawah. "
                "Anda juga dapat mengunggah file PDF aturan atau tarif toko melalui panel di samping."
                "</p></div>",
                unsafe_allow_html=True,
            )
            return

        for msg in messages:
            _render_single_chat_message(msg)


def _render_simulator_tab(
    retriever: HybridRAGRetriever,
    gemini_api_key: str,
    serpapi_key: str,
) -> None:
    st.markdown("### Simulator Harga & Anti-Rugi Marketplace")
    st.caption(
        "Seluruh perhitungan potongan, pajak PPh Pasal 22 (PMK 37/2025), harga minimal anti-rugi, "
        "batas diskon aman, dan BEP bulanan dihitung secara presisi."
    )

    col_input, col_output = st.columns([1.05, 1.25], gap="large")

    with col_input:
        st.markdown("#### 1. Kanal Jual & Struktur Biaya")
        selected_preset = st.selectbox(
            "Pilih Template Awal Kanal Jual",
            options=list(CHANNEL_PRESETS.keys()),
            key="sim_channel_preset",
            on_change=_apply_channel_preset,
        )
        preset_info = CHANNEL_PRESETS.get(selected_preset, {})
        st.caption(
            f"Template awal ilustratif ({selected_preset}): seluruh angka biaya di bawah dapat diedit "
            f"bebas sesuai tarif aktual toko Anda. {preset_info.get('note', '')}"
        )

        product_name = st.text_input(
            "Nama Produk",
            key="sim_product_name",
        )
        hpp_per_unit = st.number_input(
            "HPP per Unit (Rp)",
            min_value=0.0,
            step=500.0,
            key="sim_hpp",
        )
        selling_price = st.number_input(
            "Harga Jual Tampil (Rp)",
            min_value=0.0,
            step=500.0,
            key="sim_selling_price",
        )

        admin_pct = st.number_input(
            "Biaya Admin Kanal (%)",
            min_value=0.0,
            step=0.5,
            format="%.2f",
            key="sim_admin_pct",
        )
        promo_pct = st.number_input(
            "Biaya Promo / Gratis Ongkir (%)",
            min_value=0.0,
            step=0.5,
            format="%.2f",
            key="sim_promo_pct",
        )
        fixed_fee = st.number_input(
            "Biaya Tetap per Order (Rp)",
            min_value=0.0,
            step=250.0,
            key="sim_fixed_fee",
        )
        voucher_rp = st.number_input(
            "Voucher Penjual per Order (Rp)",
            min_value=0.0,
            step=500.0,
            key="sim_voucher",
        )

        st.markdown("**Ketentuan Pajak Marketplace (PMK Nomor 37 Tahun 2025)**")
        has_omzet_stmt = st.checkbox(
            "Surat pernyataan omzet <= Rp500 juta/tahun (WPOP bebas potong PMK 37/2025)",
            key="sim_omzet_stmt",
            on_change=_on_omzet_stmt_change,
        )
        apply_pph22_raw = st.checkbox(
            "Terapkan Potongan PPh Pasal 22 0,5% (PMK 37/2025)",
            key="sim_apply_pph22",
            disabled=bool(has_omzet_stmt),
        )
        apply_pph22 = bool(apply_pph22_raw) and not bool(has_omzet_stmt)
        if has_omzet_stmt:
            st.info(
                "Sesuai PMK 37/2025, Wajib Pajak Orang Pribadi beromzet gabungan di bawah Rp500 juta "
                "yang telah menyampaikan surat pernyataan dibebaskan dari potongan PPh Pasal 22 0,5%."
            )
        else:
            st.caption(
                "Catatan PMK 37/2025: pedagang Orang Pribadi dengan omzet tahunan di bawah Rp500 juta "
                "dapat bebas dari potongan otomatis 0,5% ini setelah menyampaikan surat pernyataan omzet."
            )

        target_margin_pct = st.number_input(
            "Target Margin Bersih (%)",
            min_value=0.0,
            step=1.0,
            format="%.1f",
            key="sim_target_margin",
        )
        fixed_monthly_cost = st.number_input(
            "Biaya Tetap Bulanan (Rp)",
            min_value=0.0,
            step=100000.0,
            key="sim_fixed_monthly",
        )

    with col_output:
        st.markdown("#### 2. Hasil Simulasi & Zona Margin")
        try:
            calc_input = MarketplaceProfitInput(
                product_name=(product_name or "").strip() or "Produk UMKM",
                hpp_per_unit=float(hpp_per_unit),
                selling_price=float(selling_price),
                admin_pct=float(admin_pct),
                promo_pct=float(promo_pct),
                fixed_fee_per_order=float(fixed_fee),
                seller_voucher_rupiah=float(voucher_rp),
                apply_pph22_05_pct=apply_pph22,
                target_margin_pct=float(target_margin_pct),
                fixed_monthly_cost=float(fixed_monthly_cost),
            )
            res = calculate_marketplace_profit(calc_input)
        except ValueError as exc:
            st.error(f"Input simulasi tidak valid: {exc}")
            return

        if res.profit_status == "PROFIT_AMAN":
            banner_cls = "status-banner-safe"
            status_desc = "Margin bersih sehat (>= 10%). Produk memiliki ruang aman untuk promosi terukur."
        elif res.profit_status == "PROFIT_TIPIS":
            banner_cls = "status-banner-warn"
            status_desc = "Margin bersih tipis (> 0% dan < 10%). Hati-hati terhadap tambahan voucher atau kenaikan tarif admin."
        else:
            banner_cls = "status-banner-danger"
            status_desc = "Harga efektif saat ini menghasilkan rugi bersih. Sesuaikan harga jual atau kurangi potongan."

        st.markdown(
            f'<div class="status-banner {banner_cls}">'
            f'<div class="status-banner-tag">STATUS: {res.profit_status}</div>'
            f'<div class="status-banner-main">Laba Bersih: '
            f'<span class="mono-num">{format_idr(res.net_profit)}</span> / unit '
            f'(<span class="mono-num">{format_pct(res.net_margin_pct)}</span>)</div>'
            f'<div class="status-banner-sub">{status_desc} '
            f'Penerimaan bersih (net payout) ke toko: <span class="mono-num">{format_idr(res.net_payout)}</span>.</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        rec_str = (
            format_idr(res.recommended_price)
            if res.recommended_price is not None
            else "Tidak Tercapai"
        )
        bep_str = (
            f"{res.bep_units_monthly:,.1f}".replace(",", "__T__").replace(".", ",").replace("__T__", ".")
            + " unit/bln"
            if res.bep_units_monthly is not None
            else "Tidak Tercapai"
        )

        m_r1_c1, m_r1_c2 = st.columns(2)
        with m_r1_c1:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-card-label">Harga Minimal Anti-Rugi</div>'
                f'<div class="metric-card-val">{format_idr(res.min_breakeven_price)}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with m_r1_c2:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-card-label">Harga Rekomendasi Target Margin</div>'
                f'<div class="metric-card-val">{rec_str}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

        m_r2_c1, m_r2_c2 = st.columns(2)
        with m_r2_c1:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-card-label">Batas Diskon Aman Maksimal</div>'
                f'<div class="metric-card-val">{format_pct(res.max_safe_discount_pct)}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with m_r2_c2:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-card-label">Titik Impas (BEP Bulanan)</div>'
                f'<div class="metric-card-val">{bep_str}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

        for warning_msg in res.warnings:
            st.warning(warning_msg)

        breakdown_rows = [
            ("Harga Jual Tampil", format_idr(res.selling_price), False),
            ("Voucher Penjual", format_idr(-float(voucher_rp)), False),
            ("Harga Efektif", format_idr(res.effective_price), False),
            ("Potongan Marketplace (Admin + Promo + Tetap)", format_idr(-res.marketplace_fee), False),
            ("PPh Pasal 22 (0,5% PMK 37/2025)", format_idr(-res.pph22_tax), False),
            ("Net Payout ke Penjual", format_idr(res.net_payout), True),
            ("HPP per Unit", format_idr(-res.hpp_per_unit), False),
            ("Laba Bersih per Unit", format_idr(res.net_profit), True),
        ]
        table_rows_html = "".join(
            f'<tr class="{"row-highlight" if is_hi else ""}">'
            f"<td>{html.escape(comp)}</td>"
            f'<td class="num-col mono-num">{html.escape(val)}</td>'
            f"</tr>"
            for comp, val, is_hi in breakdown_rows
        )
        breakdown_html = (
            '<table class="breakdown-table">'
            "<thead><tr><th>Komponen</th><th class=\"num-col\">Nominal</th></tr></thead>"
            f"<tbody>{table_rows_html}</tbody>"
            "</table>"
        )
        st.markdown(breakdown_html, unsafe_allow_html=True)

        fig = build_waterfall_figure(res, seller_voucher_rupiah=float(voucher_rp))
        st.pyplot(
            fig,
            width="stretch",
            alt="Grafik waterfall pembagian harga jual ke potongan kanal, PPh 22, HPP, dan laba bersih per unit.",
        )
        plt.close(fig)

        st.divider()
        input_sig = (
            res.product_name,
            res.hpp_per_unit,
            res.selling_price,
            res.effective_price,
            res.marketplace_fee,
            res.pph22_tax,
            target_margin_pct,
            fixed_monthly_cost,
        )
        if st.button(
            "Analisis Strategi dengan AI",
            key="btn_analyze_profit",
            type="primary",
            width="stretch",
        ):
            if not gemini_api_key:
                st.session_state["sim_ai_analysis"] = {
                    "sig": input_sig,
                    "missing_key": True,
                    "context": format_profit_context(res),
                }
            else:
                agent = LabaGuardAgent(
                    retriever=retriever,
                    api_key=gemini_api_key,
                    model_name=DEFAULT_MODEL_NAME,
                    provider="gemini",
                    serpapi_key=serpapi_key or None,
                )
                with st.spinner("Menyusun rekomendasi strategi harga dan margin..."):
                    analysis_resp = agent.analyze_profit(res)
                st.session_state["sim_ai_analysis"] = {
                    "sig": input_sig,
                    "missing_key": False,
                    "answer": analysis_resp.answer,
                    "error": analysis_resp.error,
                    "context": format_profit_context(res),
                }

        saved_analysis = st.session_state.get("sim_ai_analysis")
        if saved_analysis and saved_analysis.get("sig") == input_sig:
            if saved_analysis.get("missing_key"):
                st.warning(
                    "Layanan analisis strategi AI sedang tidak aktif sementara. "
                    "Berikut ringkasan hasil simulasi yang dapat Anda simpan:"
                )
                st.code(saved_analysis["context"], language="text")
            elif saved_analysis.get("error"):
                st.error(
                    "Maaf, analisis strategi AI sedang mengalami kendala sementara. "
                    "Berikut ringkasan hasil simulasi yang tetap dapat Anda gunakan:"
                )
                st.code(saved_analysis["context"], language="text")
            else:
                st.markdown("##### Rekomendasi Strategi AI")
                with st.container(border=True):
                    st.markdown(saved_analysis.get("answer", ""))


def _resolve_secret(key: str) -> str:
    """Resolve secret from environment variables or Streamlit Cloud secrets."""
    value = os.getenv(key, "").strip()
    if value:
        return value
    try:
        secret_val = st.secrets.get(key, "")
    except Exception:
        return ""
    cleaned = str(secret_val).strip() if secret_val else ""
    if cleaned:
        os.environ.setdefault(key, cleaned)
    return cleaned


def main() -> None:
    st.set_page_config(
        page_title="LabaGuard UMKM: Asisten Regulasi & Simulator Profit",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    load_env_file([Path(".env"), PROJECT_ROOT / ".env"])
    _init_session_state()
    _render_styles()

    gemini_api_key = _resolve_secret("GEMINI_API_KEY")
    serpapi_key = _resolve_secret("SERPAPI_API_KEY")
    _resolve_secret("GROQ_API_KEY")
    retriever = _get_session_retriever(gemini_api_key)
    _render_sidebar(retriever)

    st.markdown(
        '<div class="app-masthead">'
        '<h1 class="app-title">LabaGuard UMKM</h1>'
        '<p class="app-subtitle">'
        "Asisten konsultasi regulasi usaha 2025 hingga 2026 serta simulator harga jual "
        "anti-rugi untuk pelaku UMKM Indonesia."
        "</p></div>",
        unsafe_allow_html=True,
    )

    tab_chat, tab_sim = st.tabs(
        [
            "Konsultasi AI",
            "Simulator Harga & Anti-Rugi",
        ]
    )

    with tab_chat:
        _render_chat_tab(retriever, gemini_api_key, serpapi_key)

    with tab_sim:
        _render_simulator_tab(retriever, gemini_api_key, serpapi_key)


if __name__ == "__main__":
    main()
