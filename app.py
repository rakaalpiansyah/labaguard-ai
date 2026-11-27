import hashlib
import html
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd
import streamlit as st

import src.evaluator as evaluator
from src.agent import DEFAULT_MODEL_NAME, DEFAULT_PROVIDER, PROVIDER_MODELS, LabaGuardAgent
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
DATASET_V2_PATH = PROJECT_ROOT / "data" / "eval_dataset_v2.json"


def _get_results_dir() -> Path:
    override = os.environ.get("LABAGUARD_RESULTS_DIR", "").strip()
    return Path(override) if override else (PROJECT_ROOT / "results")

MODE_OPTIONS: Dict[str, str] = {
    "Agentic RAG + Tools": "agent_tools",
    "FAISS Vector RAG": "rag_only",
    "Zero-Shot LLM": "zero_shot",
}
MODE_CODE_TO_LABEL: Dict[str, str] = {v: k for k, v in MODE_OPTIONS.items()}
PROVIDER_OPTIONS: Dict[str, str] = {
    "Google Gemini": "gemini",
    "Groq (Open Models)": "groq",
}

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

EVAL_CONFIG_LABELS: Dict[str, str] = {
    "zero_shot": "Baseline Zero-Shot LLM",
    "rag_only": "FAISS Vector RAG",
    "agent_tools": "LabaGuard Agentic RAG + Tools",
}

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
    st.session_state.setdefault("llm_provider_label", "Google Gemini")
    st.session_state.setdefault("llm_model_name", DEFAULT_MODEL_NAME)
    if "gemini_api_key_input" not in st.session_state:
        st.session_state["gemini_api_key_input"] = os.getenv("GEMINI_API_KEY", "").strip()
    if "groq_api_key_input" not in st.session_state:
        st.session_state["groq_api_key_input"] = os.getenv("GROQ_API_KEY", "").strip()
    if "serpapi_api_key_input" not in st.session_state:
        st.session_state["serpapi_api_key_input"] = os.getenv("SERPAPI_API_KEY", "").strip()
    if "chat_mode_selector" not in st.session_state:
        st.session_state["chat_mode_selector"] = "Agentic RAG + Tools"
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


def _render_retriever_status(status_slot: Any, retriever: HybridRAGRetriever) -> None:
    doc_count = len(getattr(retriever, "_documents", []))
    if retriever.active_backend == "faiss":
        status_slot.markdown(
            f'<div class="sidebar-status-box">'
            f'<strong>Backend Aktif:</strong> FAISS Vector (<span class="mono-num">{doc_count}</span> bagian)<br>'
            f'<strong>Embedding:</strong> <span class="mono-num">models/gemini-embedding-001</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        reason_safe = html.escape(
            retriever.fallback_reason or "Mode retriever lokal TF-IDF aktif."
        )
        status_slot.markdown(
            f'<div class="sidebar-status-box">'
            f'<strong>Backend Aktif:</strong> TF-IDF Fallback (<span class="mono-num">{doc_count}</span> bagian)<br>'
            f'<strong>Alasan:</strong> {reason_safe}'
            f"</div>",
            unsafe_allow_html=True,
        )


def _render_sidebar(retriever: HybridRAGRetriever) -> Dict[str, str]:
    with st.sidebar:
        st.markdown("### LabaGuard UMKM")
        st.caption("Asisten regulasi usaha 2025 hingga 2026 dan simulator margin anti-rugi.")
        st.divider()

        st.markdown("#### Provider & Model LLM")
        selected_provider_label = st.selectbox(
            "Provider LLM",
            options=list(PROVIDER_OPTIONS.keys()),
            key="llm_provider_label",
        )
        selected_provider = PROVIDER_OPTIONS[selected_provider_label]
        model_choices = PROVIDER_MODELS[selected_provider]
        if st.session_state.get("llm_model_name") not in model_choices:
            st.session_state["llm_model_name"] = model_choices[0]
        selected_model = st.selectbox(
            "Model LLM",
            options=model_choices,
            key="llm_model_name",
        )

        st.markdown("#### Kunci API")
        st.text_input(
            "Google Gemini API Key",
            type="password",
            key="gemini_api_key_input",
            help="Mengaktifkan LLM Gemini dan vector embedding FAISS (models/gemini-embedding-001).",
        )
        gemini_key = st.session_state.get("gemini_api_key_input", "").strip()

        if selected_provider == "groq":
            st.text_input(
                "Groq API Key",
                type="password",
                key="groq_api_key_input",
                help="Diperlukan saat memilih provider Groq (Open Models).",
            )
        groq_key = st.session_state.get("groq_api_key_input", "").strip()

        with st.expander("Kunci Opsional (SerpAPI Google Search)"):
            st.text_input(
                "SerpAPI Key (Opsional)",
                type="password",
                key="serpapi_api_key_input",
                help="Opsional: aktifkan Google Search via SerpAPI; kosongkan untuk fallback DuckDuckGo.",
            )
        serpapi_key = st.session_state.get("serpapi_api_key_input", "").strip()

        active_llm_key = gemini_key if selected_provider == "gemini" else groq_key
        active_key_env = "GEMINI_API_KEY" if selected_provider == "gemini" else "GROQ_API_KEY"
        if active_llm_key:
            st.markdown(
                f'<div class="sidebar-status-box">'
                f'<strong>Status API Key:</strong> Tersambung ke '
                f'<code>{html.escape(selected_provider)}</code> '
                f'(<code>{html.escape(selected_model)}</code>)'
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.warning(
                f"{active_key_env} belum diisi. Tab Simulator Profit dan pencarian dokumen lokal "
                "tetap berjalan penuh, sementara sintesis jawaban AI menunggu API key."
            )

        st.divider()
        st.markdown("#### Mode Perbandingan Chat")
        selected_mode_label = st.radio(
            "Mode Percakapan AI",
            options=list(MODE_OPTIONS.keys()),
            key="chat_mode_selector",
            help="Bandingkan Agentic RAG + 4 Tool terhadap FAISS Vector RAG dan Zero-Shot LLM.",
        )
        selected_mode_code = MODE_OPTIONS[selected_mode_label]

        st.divider()
        st.markdown("#### Status Backend Retriever")
        retriever_status_slot = st.empty()
        _render_retriever_status(retriever_status_slot, retriever)

        st.divider()
        st.markdown("#### Tambah Dokumen PDF (PyMuPDF)")
        uploaded_pdf = st.file_uploader(
            "Unggah Dokumen PDF Tambahan",
            type=["pdf"],
            key="pdf_uploader",
            help="Ekstrak PDF aturan pajak, tarif marketplace, atau SOP usaha ke indeks sesi aktif.",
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
                safe_name = Path(uploaded_pdf.name).name or "dokumen_pengguna.pdf"
                try:
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        temp_path = Path(tmp_dir) / safe_name
                        temp_path.write_bytes(raw_bytes)
                        added_count = retriever.add_pdf(temp_path)
                    ingest_log[file_sig] = {
                        "status": "ok",
                        "name": safe_name,
                        "chunks": added_count,
                    }
                except ValueError as exc:
                    ingest_log[file_sig] = {
                        "status": "error",
                        "name": safe_name,
                        "message": str(exc),
                    }
                except Exception as exc:
                    ingest_log[file_sig] = {
                        "status": "error",
                        "name": safe_name,
                        "message": f"Gagal memproses PDF: {exc}",
                    }
                _render_retriever_status(retriever_status_slot, retriever)

            outcome = ingest_log[file_sig]
            if outcome["status"] == "ok":
                st.success(
                    f"{outcome['name']}: {outcome['chunks']} bagian berhasil ditambahkan ke indeks RAG."
                )
            else:
                st.error(f"{outcome['name']}: {outcome['message']}")

        ingested_ok = [
            v for v in st.session_state.get("pdf_ingest_results", {}).values() if v.get("status") == "ok"
        ]
        if ingested_ok:
            st.caption(
                "PDF terindeks di sesi ini: "
                + ", ".join(f"{item['name']} ({item['chunks']} bagian)" for item in ingested_ok)
            )

        st.divider()
        if st.button("Reset Percakapan", key="reset_chat_btn", width="stretch"):
            st.session_state["chat_messages"] = []
            st.rerun()

    return {
        "provider": selected_provider,
        "model_name": selected_model,
        "gemini_api_key": gemini_key,
        "active_api_key": active_llm_key,
        "serpapi_key": serpapi_key,
        "mode_code": selected_mode_code,
    }


def _render_tool_traces_expander(traces: List[Dict[str, Any]]) -> None:
    if not traces:
        return
    with st.expander(f"Jejak Tool & Bukti Perhitungan ({len(traces)} pemanggilan)"):
        for idx, trace in enumerate(traces, start=1):
            t_name = html.escape(str(trace.get("tool_name", "")))
            args_json = html.escape(
                json.dumps(trace.get("args", {}), ensure_ascii=False, indent=2)
            )
            preview = html.escape(str(trace.get("output_preview", "")))
            st.markdown(
                f'<div class="trace-box">'
                f'<strong>[{idx}] Tool:</strong> <code>{t_name}</code><br>'
                f'<strong>Parameter:</strong><pre style="margin:0.35rem 0;">{args_json}</pre>'
                f'<strong>Ringkasan Output:</strong><div style="margin-top:0.25rem;">{preview}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )


def _render_citations_expander(
    chunks: List[Dict[str, Any]],
    citations: List[str],
) -> None:
    if not chunks and not citations:
        return
    count_label = len(chunks) if chunks else len(citations)
    with st.expander(f"Sumber Rujukan Dokumen ({count_label} sumber)"):
        for chunk in chunks:
            src = html.escape(str(chunk.get("source_file", "unknown")))
            sec = html.escape(str(chunk.get("section_title", "Umum")))
            backend = html.escape(str(chunk.get("backend", "tfidf")))
            score = float(chunk.get("score", 0.0))
            excerpt = html.escape(str(chunk.get("content", ""))[:420])
            st.markdown(
                f'<div class="citation-box">'
                f'<strong>{src}</strong> | Bagian: <em>{sec}</em> | '
                f'Skor: <span class="mono-num">{score:.4f}</span> ({backend})<br>'
                f'<div style="margin-top:0.35rem; color:#475551;">{excerpt}...</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        if citations:
            st.markdown("**Daftar Sitasi Terverifikasi:**")
            for cit in citations:
                st.markdown(f"- `{cit}`")


def _render_single_chat_message(
    msg: Dict[str, Any],
    retriever: HybridRAGRetriever,
    selected_mode_code: str,
) -> None:
    role = msg.get("role", "assistant")
    with st.chat_message(role):
        if role == "assistant":
            if msg.get("warning"):
                st.warning(msg["warning"])
            if msg.get("error"):
                st.error(
                    f"Terjadi kendala saat memanggil model AI: {msg['error']}. "
                    "Periksa kunci GEMINI_API_KEY atau kuota API di sidebar."
                )
            st.markdown(msg.get("content", ""))

            _render_tool_traces_expander(msg.get("tool_traces", []))
            _render_citations_expander(
                msg.get("retrieved_chunks", []),
                msg.get("citations", []),
            )
            latency_val = float(msg.get("latency", 0.0) or 0.0)
            mode_tag = msg.get("mode", selected_mode_code)
            st.caption(
                f"Mode: {mode_tag} | Retriever: {retriever.active_backend} | Latensi: {latency_val:.3f} detik"
            )
        else:
            st.markdown(msg.get("content", ""))


def _render_chat_tab(
    retriever: HybridRAGRetriever,
    sidebar_cfg: Dict[str, str],
) -> None:
    effective_api_key = sidebar_cfg.get("active_api_key", "")
    selected_mode_code = sidebar_cfg.get("mode_code", "agent_tools")
    provider = sidebar_cfg.get("provider", DEFAULT_PROVIDER)
    model_name = sidebar_cfg.get("model_name", DEFAULT_MODEL_NAME)
    serpapi_key = sidebar_cfg.get("serpapi_key", "")
    active_key_env = "GROQ_API_KEY" if provider == "groq" else "GEMINI_API_KEY"

    st.markdown("### Asisten Chat Agent")
    st.caption(
        "Konsultasi perizinan (NIB OSS, Halal BPJPH, SPP-IRT), pajak UMKM terbaru "
        "(PMK 37/2025 dan PP 20/2026), serta perhitungan profit marketplace berbasis tool deterministik."
    )

    st.markdown("**Pertanyaan Cepat Siap Uji**")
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
        "Tanyakan simulasi profit marketplace, PMK 37/2025, PP 20/2026, NIB, atau halal SEHATI...",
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
                _render_single_chat_message(msg, retriever, selected_mode_code)

            if not effective_api_key:
                retrieved_local = (
                    retriever.retrieve(clean_query, top_k=3)
                    if selected_mode_code in ("agent_tools", "rag_only")
                    else []
                )
                local_chunks_payload = [
                    {
                        "source_file": c.source_file,
                        "section_title": c.section_title,
                        "score": c.score,
                        "backend": c.backend,
                        "content": c.content,
                    }
                    for c in retrieved_local
                ]
                local_citations = list(
                    dict.fromkeys(f"{c.source_file} ({c.section_title})" for c in retrieved_local)
                )
                fallback_msg = (
                    f"{active_key_env} belum diisi di sidebar, sehingga model bahasa belum aktif. "
                    + (
                        "Berikut cuplikan dokumen regulasi lokal yang ditemukan oleh retriever:"
                        if local_chunks_payload
                        else f"Masukkan {active_key_env} untuk menjalankan mode Zero-Shot, atau gunakan Tab Simulator Harga & Anti-Rugi secara offline."
                    )
                )
                assistant_msg: Dict[str, Any] = {
                    "role": "assistant",
                    "content": fallback_msg,
                    "mode": f"{selected_mode_code}_offline_fallback",
                    "latency": 0.0,
                    "tool_traces": [],
                    "retrieved_chunks": local_chunks_payload,
                    "citations": local_citations,
                    "warning": f"{active_key_env} belum diisi. Masukkan API key di sidebar untuk mengaktifkan generasi jawaban AI.",
                    "error": None,
                }
            else:
                agent = LabaGuardAgent(
                    retriever=retriever,
                    api_key=effective_api_key,
                    model_name=model_name,
                    provider=provider,  # type: ignore[arg-type]
                    serpapi_key=serpapi_key or None,
                )
                mode_label = MODE_CODE_TO_LABEL.get(selected_mode_code, selected_mode_code)
                with st.spinner(f"Memproses pertanyaan pada mode {mode_label}..."):
                    resp = agent.ask(
                        clean_query,
                        chat_history=history_payload,
                        mode=selected_mode_code,  # type: ignore[arg-type]
                        top_k=3,
                    )

                traces_payload = [
                    {
                        "tool_name": t.tool_name,
                        "args": t.args,
                        "output_preview": t.output_preview,
                    }
                    for t in resp.tool_traces
                ]
                chunks_payload = [
                    {
                        "source_file": c.source_file,
                        "section_title": c.section_title,
                        "score": c.score,
                        "backend": c.backend,
                        "content": c.content,
                    }
                    for c in resp.retrieved_chunks
                ]
                assistant_msg = {
                    "role": "assistant",
                    "content": resp.answer,
                    "mode": resp.mode,
                    "latency": resp.latency_seconds,
                    "tool_traces": traces_payload,
                    "retrieved_chunks": chunks_payload,
                    "citations": resp.citations,
                    "warning": None,
                    "error": resp.error,
                }

            st.session_state["chat_messages"].append(assistant_msg)
            _render_single_chat_message(assistant_msg, retriever, selected_mode_code)
            return

        messages = st.session_state.get("chat_messages", [])
        if not messages:
            mode_name = MODE_CODE_TO_LABEL.get(selected_mode_code, selected_mode_code)
            backend_label = (
                "FAISS Vector"
                if retriever.active_backend == "faiss"
                else "TF-IDF Fallback"
            )
            st.markdown(
                f'<div class="empty-state-box">'
                f'<div class="empty-state-title">Siap Memulai Konsultasi LabaGuard UMKM</div>'
                f'<p class="empty-state-body">'
                f'Mode aktif saat ini: <strong>{html.escape(mode_name)}</strong> dengan retriever '
                f'<strong>{backend_label}</strong>. Pilih salah satu tombol Pertanyaan Cepat di atas '
                f'atau tulis pertanyaan Anda pada kolom pesan di bawah.'
                f"</p></div>",
                unsafe_allow_html=True,
            )
            return

        for msg in messages:
            _render_single_chat_message(msg, retriever, selected_mode_code)


def _render_simulator_tab(
    retriever: HybridRAGRetriever,
    sidebar_cfg: Dict[str, str],
) -> None:
    effective_api_key = sidebar_cfg.get("active_api_key", "")
    provider = sidebar_cfg.get("provider", DEFAULT_PROVIDER)
    model_name = sidebar_cfg.get("model_name", DEFAULT_MODEL_NAME)
    serpapi_key = sidebar_cfg.get("serpapi_key", "")
    active_key_env = "GROQ_API_KEY" if provider == "groq" else "GEMINI_API_KEY"

    st.markdown("### Simulator Harga & Anti-Rugi Marketplace")
    st.caption(
        "Seluruh perhitungan potongan, pajak PPh Pasal 22 (PMK 37/2025), harga minimal anti-rugi, "
        "batas diskon aman, dan BEP bulanan dihitung secara deterministik oleh Python."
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
            if not effective_api_key:
                st.session_state["sim_ai_analysis"] = {
                    "sig": input_sig,
                    "missing_key": True,
                    "key_env": active_key_env,
                    "model_name": model_name,
                    "context": format_profit_context(res),
                }
            else:
                agent = LabaGuardAgent(
                    retriever=retriever,
                    api_key=effective_api_key,
                    model_name=model_name,
                    provider=provider,  # type: ignore[arg-type]
                    serpapi_key=serpapi_key or None,
                )
                with st.spinner(f"Menyusun rekomendasi strategi margin dan harga bersama {provider} ({model_name})..."):
                    analysis_resp = agent.analyze_profit(res)
                st.session_state["sim_ai_analysis"] = {
                    "sig": input_sig,
                    "missing_key": False,
                    "key_env": active_key_env,
                    "model_name": model_name,
                    "answer": analysis_resp.answer,
                    "error": analysis_resp.error,
                    "latency": analysis_resp.latency_seconds,
                    "context": format_profit_context(res),
                }

        saved_analysis = st.session_state.get("sim_ai_analysis")
        if saved_analysis and saved_analysis.get("sig") == input_sig:
            if saved_analysis.get("missing_key"):
                st.warning(
                    f"{saved_analysis.get('key_env', active_key_env)} belum diisi di sidebar. "
                    "Berikut ringkasan hasil deterministik yang siap Anda salin:"
                )
                st.code(saved_analysis["context"], language="text")
            elif saved_analysis.get("error"):
                st.error(f"Gagal menyusun analisis AI: {saved_analysis['error']}")
                st.code(saved_analysis["context"], language="text")
            else:
                st.markdown("##### Rekomendasi Strategi AI")
                with st.container(border=True):
                    st.markdown(saved_analysis.get("answer", ""))
                st.caption(
                    f"Model: {saved_analysis.get('model_name', model_name)} | "
                    f"Latensi analisis: {saved_analysis.get('latency', 0.0):.3f} detik"
                )


def _summarize_dataset_structure() -> Tuple[int, Dict[str, int]]:
    if not DATASET_V2_PATH.exists():
        return 0, {}
    try:
        items = json.loads(DATASET_V2_PATH.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            return 0, {}
        counts: Dict[str, int] = {}
        for item in items:
            cat = str(item.get("category", "LAINNYA"))
            counts[cat] = counts.get(cat, 0) + 1
        return len(items), counts
    except Exception:
        return 0, {}


def _render_evaluation_tab() -> None:
    st.markdown("### Lab Evaluasi & Bukti Ilmiah")
    st.caption(
        "Menampilkan hasil pengujian empiris nyata dari results/eval_results.json tanpa angka buatan."
    )

    results_dir = _get_results_dir()
    eval_results = evaluator.load_evaluation_results(results_dir / "eval_results.json")
    summary_by_mode = eval_results.get("summary_by_mode") if isinstance(eval_results, dict) else None

    if eval_results is None or not isinstance(summary_by_mode, dict) or not summary_by_mode:
        total_q, cat_counts = _summarize_dataset_structure()
        st.markdown(
            '<div class="empty-state-box">'
            '<div class="empty-state-title">Hasil Evaluasi Live Belum Tersedia</div>'
            '<p class="empty-state-body">'
            'File <code>results/eval_results.json</code> belum ditemukan di direktori kerja. '
            'Aplikasi tidak menampilkan angka evaluasi buatan. Jalankan evaluasi live terlebih dahulu '
            'dengan <code>GEMINI_API_KEY</code> aktif melalui perintah berikut:'
            "</p></div>",
            unsafe_allow_html=True,
        )
        st.code(
            "python scripts/run_evaluation.py\npython scripts/generate_poster_charts.py",
            language="bash",
        )

        col_cfg, col_met = st.columns(2)
        with col_cfg:
            st.markdown("#### 3 Konfigurasi yang Diuji")
            st.markdown(
                "- **Baseline Zero-Shot LLM:** `gemini-3.1-flash-lite` tanpa konteks dokumen dan tanpa tool.\n"
                "- **FAISS Vector RAG:** `gemini-3.1-flash-lite` dengan top-3 konteks dokumen dari indeks FAISS.\n"
                "- **LabaGuard Agentic RAG + Tools:** `create_agent` dengan 4 tool (`search_umkm_regulations`, "
                "`calculate_umkm_profit`, `web_search`, `open_url`)."
            )
        with col_met:
            st.markdown("#### Metrik Kuantitatif & Cakupan Dataset")
            if total_q > 0:
                cat_summary = ", ".join(f"{k}: {v} soal" for k, v in cat_counts.items())
                st.markdown(f"- **Dataset Uji:** `{DATASET_V2_PATH.name}` ({total_q} skenario; {cat_summary}).")
            st.markdown(
                "- **Retrieval Recall@3 (%):** perbandingan `FAISS Vector` vs `TF-IDF Cosine`.\n"
                "- **Fact Coverage Score (0,00 sampai 1,00):** ketepatan fakta hukum wajib.\n"
                "- **Numerical Accuracy (%):** kesesuaian angka profit dalam toleransi <= 1%.\n"
                "- **Citation / Groundedness Rate (%):** keterlacakan rujukan sumber resmi.\n"
                "- **Average Response Latency (detik):** rata-rata waktu respons tiap konfigurasi."
            )

        offline_path = results_dir / "offline_verification.json"
        if offline_path.exists():
            offline_data = evaluator.load_evaluation_results(offline_path)
            if offline_data is not None:
                st.divider()
                st.markdown("#### Verifikasi Komponen Lokal (Non-Benchmark API LLM)")
                st.info(
                    "Data di bawah berasal dari results/offline_verification.json (pengujian komponen lokal, "
                    "bukan hasil benchmark live API LLM 3-konfigurasi)."
                )
                st.json(offline_data)
        return

    raw_metadata = eval_results.get("metadata")
    metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
    evaluated_samples_safe = html.escape(str(eval_results.get("evaluated_samples", 0)))
    st.markdown(
        f'<div class="surface-card">'
        f'<strong>Model:</strong> <code>{html.escape(str(metadata.get("model_name", DEFAULT_MODEL_NAME)))}</code> | '
        f'<strong>Jumlah Skenario:</strong> <span class="mono-num">{evaluated_samples_safe}</span> | '
        f'<strong>Backend Retriever:</strong> <code>{html.escape(str(metadata.get("retriever_backend", "-")))}</code> | '
        f'<strong>Dataset:</strong> <code>{html.escape(str(metadata.get("dataset_path", "data/eval_dataset_v2.json")))}</code>'
        f"</div>",
        unsafe_allow_html=True,
    )

    summary_by_mode = eval_results["summary_by_mode"]
    summary_rows: List[Dict[str, Any]] = []
    for mode_code in ("zero_shot", "rag_only", "agent_tools"):
        if mode_code not in summary_by_mode:
            continue
        stats = summary_by_mode[mode_code]
        summary_rows.append(
            {
                "Konfigurasi": EVAL_CONFIG_LABELS.get(mode_code, mode_code),
                "Overall Score (%)": round(float(stats.get("overall_score_pct", 0.0)), 2),
                "Fact Coverage Regulasi 2025-2026": round(
                    float(stats.get("fact_coverage_regulasi_2025_2026", 0.0)), 4
                ),
                "Fact Coverage Legalitas": round(
                    float(stats.get("fact_coverage_legalitas", 0.0)), 4
                ),
                "Numerical Accuracy (%)": round(
                    float(stats.get("numerical_accuracy_pct", 0.0)), 2
                ),
                "Citation Rate (%)": round(float(stats.get("citation_rate_pct", 0.0)), 2),
                "Avg Latency (s)": round(float(stats.get("avg_latency_seconds", 0.0)), 3),
            }
        )

    st.markdown("#### Perbandingan Metrik 3 Konfigurasi")
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    retrieval_comp = eval_results.get("retrieval_comparison", {})
    if isinstance(retrieval_comp, dict) and retrieval_comp:
        ret_rows = []
        for backend_key, ret_stats in retrieval_comp.items():
            if not isinstance(ret_stats, dict):
                continue
            ret_rows.append(
                {
                    "Retriever": backend_key.upper(),
                    "Total Soal Regulasi/Legalitas": ret_stats.get("total_questions", 0),
                    "Hits (@3)": ret_stats.get("hits", 0),
                    "Recall@3 (%)": round(float(ret_stats.get("recall_at_3_pct", 0.0)), 2),
                }
            )
        if ret_rows:
            st.markdown("#### Perbandingan Akurasi Retrieval (`Recall@3`)")
            st.dataframe(pd.DataFrame(ret_rows), width="stretch", hide_index=True)

    acc_chart = results_dir / "chart_accuracy_comparison.png"
    trd_chart = results_dir / "chart_tradeoff_latency.png"
    if acc_chart.exists() or trd_chart.exists():
        st.markdown("#### Grafik Bukti Empiris")
        ch_c1, ch_c2 = st.columns(2)
        with ch_c1:
            if acc_chart.exists():
                st.image(
                    str(acc_chart),
                    caption="Perbandingan Akurasi Faktual dan Numerik Antar Konfigurasi",
                    width="stretch",
                    alt="Grafik batang perbandingan akurasi regulasi, legalitas, dan numerik antar tiga konfigurasi.",
                )
        with ch_c2:
            if trd_chart.exists():
                st.image(
                    str(trd_chart),
                    caption="Trade-Off Akurasi Gabungan terhadap Latensi Respons",
                    width="stretch",
                    alt="Grafik scatter trade-off antara rata-rata latensi respons dan skor akurasi gabungan.",
                )
    else:
        st.info(
            "Grafik evaluasi belum dibuat. Jalankan `python scripts/generate_poster_charts.py` "
            "untuk membuat gambar grafik dari results/eval_results.json."
        )

    records = eval_results.get("records", [])
    if isinstance(records, list) and records:
        with st.expander(f"Rincian Per Skenario Uji ({len(records)} soal)"):
            rec_rows = []
            for rec in records:
                modes_info = rec.get("modes", {})
                rec_rows.append(
                    {
                        "ID": rec.get("id"),
                        "Kategori": rec.get("category"),
                        "Pertanyaan": str(rec.get("question", ""))[:90],
                        "Sumber Harapan": rec.get("expected_source", ""),
                        "Latensi Agentic (s)": modes_info.get("agent_tools", {}).get(
                            "latency_seconds", None
                        ),
                    }
                )
            st.dataframe(pd.DataFrame(rec_rows), width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="LabaGuard UMKM: Asisten Regulasi & Simulator Profit",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    load_env_file([Path(".env"), PROJECT_ROOT / ".env"])
    _init_session_state()
    _render_styles()

    initial_key = st.session_state.get("gemini_api_key_input", "").strip()
    retriever = _get_session_retriever(initial_key)
    sidebar_cfg = _render_sidebar(retriever)
    gemini_key = sidebar_cfg.get("gemini_api_key", "")
    if gemini_key != initial_key:
        retriever = _get_session_retriever(gemini_key)

    st.markdown(
        '<div class="app-masthead">'
        '<h1 class="app-title">LabaGuard UMKM</h1>'
        '<p class="app-subtitle">'
        "Asisten AI Agentic RAG untuk kepatuhan regulasi UMKM 2025 hingga 2026 serta "
        "simulator perhitungan profit marketplace anti-rugi."
        "</p></div>",
        unsafe_allow_html=True,
    )

    tab_chat, tab_sim, tab_eval = st.tabs(
        [
            "Asisten Chat Agent",
            "Simulator Harga & Anti-Rugi",
            "Lab Evaluasi & Bukti Ilmiah",
        ]
    )

    with tab_chat:
        _render_chat_tab(retriever, sidebar_cfg)

    with tab_sim:
        _render_simulator_tab(retriever, sidebar_cfg)

    with tab_eval:
        _render_evaluation_tab()


if __name__ == "__main__":
    main()
