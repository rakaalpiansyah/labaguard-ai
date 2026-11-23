import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluator import load_evaluation_results

MODE_ORDER = ("zero_shot", "rag_only", "agent_tools")
MODE_LABELS = {
    "zero_shot": "Baseline Zero-Shot LLM",
    "rag_only": "FAISS Vector RAG",
    "agent_tools": "LabaGuard Agentic",
}
MODE_COLORS = {
    "zero_shot": "#64748B",
    "rag_only": "#0284C7",
    "agent_tools": "#0F766E",
}
HIGHLIGHT_AMBER = "#D97706"
STATUS_WARN_FG = "#B45309"
INK_PRIMARY = "#14221F"
INK_SECONDARY = "#475551"
GRID_COLOR = "#CBD5E1"
BG_SURFACE = "#FFFFFF"


def _apply_chart_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Plus Jakarta Sans", "DejaVu Sans", "Arial"],
            "font.size": 10,
            "axes.titlesize": 12.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "svg.fonttype": "none",
        }
    )


def _style_clean_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors=INK_PRIMARY, labelsize=10)
    ax.set_axisbelow(True)


def _build_accuracy_chart(summary_by_mode: Dict[str, Dict[str, Any]], out_dir: Path) -> Tuple[Path, Path]:
    categories = [
        "Regulasi\n2025-2026",
        "Legalitas\nDasar UMKM",
        "Akurasi Numerik\nSimulasi Profit",
    ]

    values_by_mode: Dict[str, List[float]] = {}
    for mode in MODE_ORDER:
        stats = summary_by_mode[mode]
        values_by_mode[mode] = [
            round(float(stats.get("fact_coverage_regulasi_2025_2026", 0.0)) * 100.0, 1),
            round(float(stats.get("fact_coverage_legalitas", 0.0)) * 100.0, 1),
            round(float(stats.get("numerical_accuracy_pct", 0.0)), 1),
        ]

    fig, ax = plt.subplots(figsize=(8.2, 4.9), facecolor=BG_SURFACE)
    _style_clean_axes(ax)

    x = np.arange(len(categories))
    bar_width = 0.25
    offsets = (-bar_width, 0.0, bar_width)

    for idx, mode in enumerate(MODE_ORDER):
        vals = values_by_mode[mode]
        is_ours = mode == "agent_tools"
        bars = ax.bar(
            x + offsets[idx],
            vals,
            width=bar_width,
            label=MODE_LABELS[mode],
            color=MODE_COLORS[mode],
            edgecolor=INK_PRIMARY if is_ours else "#FFFFFF",
            linewidth=1.3 if is_ours else 0.6,
            zorder=3,
        )
        for bar, val in zip(bars, vals):
            ax.annotate(
                f"{val:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold" if is_ours else "normal",
                color=INK_PRIMARY if is_ours else INK_SECONDARY,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10, color=INK_PRIMARY)
    ax.set_ylabel("Skor Evaluasi (%)", fontsize=10.5, color=INK_PRIMARY, labelpad=8)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color=GRID_COLOR, alpha=0.7, zorder=0)

    ax.set_title(
        "Perbandingan Akurasi Faktual dan Numerik Antar Konfigurasi",
        fontsize=12.5,
        fontweight="bold",
        color=INK_PRIMARY,
        pad=28,
        loc="left",
    )
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 1.09),
        ncol=3,
        frameon=False,
        handlelength=1.4,
        columnspacing=1.3,
    )

    fig.tight_layout()
    svg_path = out_dir / "chart_accuracy_comparison.svg"
    png_path = out_dir / "chart_accuracy_comparison.png"
    fig.savefig(svg_path, format="svg", bbox_inches="tight", facecolor=BG_SURFACE)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", facecolor=BG_SURFACE)
    plt.close(fig)
    return svg_path, png_path


def _build_tradeoff_chart(summary_by_mode: Dict[str, Dict[str, Any]], out_dir: Path) -> Tuple[Path, Path]:
    markers = {
        "zero_shot": "o",
        "rag_only": "s",
        "agent_tools": "D",
    }
    sizes = {
        "zero_shot": 160,
        "rag_only": 170,
        "agent_tools": 220,
    }

    points = []
    for mode in MODE_ORDER:
        stats = summary_by_mode[mode]
        lat = float(stats.get("avg_latency_seconds", 0.0))
        score = float(stats.get("overall_score_pct", 0.0))
        points.append((mode, lat, score))

    latencies = [p[1] for p in points]
    max_lat = max(latencies) if latencies else 1.0
    x_upper = max(max_lat * 1.38, max_lat + 0.6, 1.0)
    x_mid = x_upper * 0.55

    fig, ax = plt.subplots(figsize=(8.0, 4.9), facecolor=BG_SURFACE)
    _style_clean_axes(ax)

    # Subtle reference line at Zero-Shot baseline overall score
    zs_score = points[0][2]
    ax.axhline(
        y=zs_score,
        color=HIGHLIGHT_AMBER,
        linestyle="--",
        linewidth=1.2,
        alpha=0.85,
        zorder=1,
    )
    place_below = zs_score >= 18.0
    ax.text(
        x_upper * 0.98,
        zs_score - 2.4 if place_below else zs_score + 2.4,
        f"Ambang Baseline Zero-Shot ({zs_score:.1f}%)",
        fontsize=10,
        color=STATUS_WARN_FG,
        fontweight="bold",
        va="top" if place_below else "bottom",
        ha="right",
    )

    # Sort by latency to distribute vertical offsets cleanly when points are close
    sorted_idx = sorted(range(len(points)), key=lambda i: (points[i][1], points[i][2]))
    vertical_slots = {sorted_idx[0]: 16, sorted_idx[1]: -24, sorted_idx[2]: 10}

    for idx, (mode, lat, score) in enumerate(points):
        is_ours = mode == "agent_tools"
        ax.scatter(
            [lat],
            [score],
            s=sizes[mode],
            marker=markers[mode],
            color=MODE_COLORS[mode],
            edgecolor=INK_PRIMARY if is_ours else "#FFFFFF",
            linewidth=1.6 if is_ours else 0.9,
            label=MODE_LABELS[mode],
            zorder=4,
        )

        if is_ours:
            ax.scatter(
                [lat],
                [score],
                s=430,
                marker="o",
                facecolors="none",
                edgecolors=HIGHLIGHT_AMBER,
                linewidths=1.8,
                linestyle="--",
                zorder=3,
            )

        ha = "right" if lat > x_mid else "left"
        dx = -18 if ha == "right" else 14
        dy = vertical_slots.get(idx, 12)
        if score > 94 and dy > 0:
            dy = -26

        label_text = f"{MODE_LABELS[mode]}\n({lat:.2f}s, {score:.1f}%)"
        ax.annotate(
            label_text,
            xy=(lat, score),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=10,
            fontweight="bold" if is_ours else "normal",
            color=INK_PRIMARY,
            bbox=(
                {
                    "boxstyle": "round,pad=0.35",
                    "facecolor": "#FFFBEB",
                    "edgecolor": HIGHLIGHT_AMBER,
                    "linewidth": 1.0,
                }
                if is_ours
                else None
            ),
            zorder=5,
        )

    ax.set_xlim(0.0, x_upper)
    ax.set_ylim(0.0, 118.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Rata-Rata Latensi Respons (detik)", fontsize=10.5, color=INK_PRIMARY, labelpad=8)
    ax.set_ylabel("Skor Akurasi Gabungan (%)", fontsize=10.5, color=INK_PRIMARY, labelpad=8)
    ax.grid(True, linestyle="--", linewidth=0.7, color=GRID_COLOR, alpha=0.65, zorder=0)

    ax.set_title(
        "Trade-Off Akurasi Gabungan terhadap Latensi Respons",
        fontsize=12.5,
        fontweight="bold",
        color=INK_PRIMARY,
        pad=28,
        loc="left",
    )
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 1.09),
        ncol=3,
        frameon=False,
        markerscale=0.72,
        handletextpad=0.45,
        columnspacing=1.2,
    )

    fig.tight_layout()
    svg_path = out_dir / "chart_tradeoff_latency.svg"
    png_path = out_dir / "chart_tradeoff_latency.png"
    fig.savefig(svg_path, format="svg", bbox_inches="tight", facecolor=BG_SURFACE)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", facecolor=BG_SURFACE)
    plt.close(fig)
    return svg_path, png_path


def generate_charts(
    results_path: str | Path = "results/eval_results.json",
    output_dir: str | Path = "results",
) -> Dict[str, Path]:
    """Generate 300 DPI PNG and SVG scientific poster charts from real evaluation JSON."""
    res_path = Path(results_path)
    if not res_path.exists():
        raise FileNotFoundError(
            f"File hasil evaluasi tidak ditemukan: {res_path}. "
            "Jalankan scripts/run_evaluation.py terlebih dahulu."
        )

    data = load_evaluation_results(res_path)
    summary_by_mode = data.get("summary_by_mode") if isinstance(data, dict) else None
    if not isinstance(summary_by_mode, dict):
        raise ValueError(
            f"Format hasil evaluasi pada {res_path} tidak valid atau tidak memiliki 'summary_by_mode'."
        )

    for required_mode in MODE_ORDER:
        if not isinstance(summary_by_mode.get(required_mode), dict):
            raise ValueError(
                f"Data mode '{required_mode}' tidak ditemukan atau tidak valid di summary_by_mode pada {res_path}."
            )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _apply_chart_rcparams()
    acc_svg, acc_png = _build_accuracy_chart(summary_by_mode, out_dir)
    trd_svg, trd_png = _build_tradeoff_chart(summary_by_mode, out_dir)

    return {
        "accuracy_svg": acc_svg,
        "accuracy_png": acc_png,
        "tradeoff_svg": trd_svg,
        "tradeoff_png": trd_png,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Hasilkan grafik SVG dan PNG 300 DPI dari results/eval_results.json."
    )
    parser.add_argument(
        "--results",
        type=str,
        default="results/eval_results.json",
        help="Jalur file JSON hasil evaluasi.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Direktori output untuk grafik SVG dan PNG.",
    )
    args = parser.parse_args()

    try:
        paths = generate_charts(results_path=args.results, output_dir=args.output_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("Grafik poster ilmiah berhasil dibuat:")
    for key, fpath in paths.items():
        print(f"- {key}: {fpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
