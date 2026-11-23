import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import AgentChatResponse, DEFAULT_MODEL_NAME, LabaGuardAgent
from src.evaluator import evaluate_three_way_comparison
from src.rag_engine import HybridRAGRetriever


MODE_LABELS = {
    "zero_shot": "Baseline Zero-Shot LLM",
    "rag_only": "FAISS Vector RAG",
    "agent_tools": "LabaGuard Agentic RAG + Tools",
}


def load_env_file(env_paths: List[Path]) -> None:
    """Load environment variables from .env files without overriding set vars."""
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


def _invoke_with_rate_guard(
    agent: LabaGuardAgent,
    question: str,
    mode: str,
    delay_seconds: float,
    counter: Dict[str, int],
) -> AgentChatResponse:
    """Call agent.ask with polite rate-limit delay and one retry on transient 429."""
    if counter["calls"] > 0 and delay_seconds > 0:
        time.sleep(delay_seconds)

    counter["calls"] += 1
    resp = agent.ask(question, mode=mode, top_k=3)

    if resp.error and any(
        token in resp.error.lower() for token in ("429", "resource_exhausted", "rate limit")
    ):
        backoff = max(delay_seconds * 4.0, 5.0)
        print(
            f"  [Peringatan Rate Limit] Menunggu {backoff:.1f}s lalu mencoba ulang ({mode})...",
            flush=True,
        )
        time.sleep(backoff)
        resp = agent.ask(question, mode=mode, top_k=3)

    return resp


def write_summary_csv(results: Dict[str, Any], csv_path: Path) -> None:
    """Export 3-mode summary metrics into a flat CSV table."""
    summary_by_mode = results.get("summary_by_mode", {})
    retrieval_comp = results.get("retrieval_comparison", {})
    tfidf_recall = retrieval_comp.get("tfidf", {}).get("recall_at_3_pct")
    faiss_recall = retrieval_comp.get("faiss", {}).get("recall_at_3_pct")

    fieldnames = [
        "mode",
        "mode_label",
        "evaluated_samples",
        "avg_fact_coverage",
        "fact_coverage_regulasi_2025_2026",
        "fact_coverage_legalitas",
        "numerical_accuracy_pct",
        "citation_rate_pct",
        "avg_latency_seconds",
        "overall_score_pct",
        "tfidf_recall_at_3_pct",
        "faiss_recall_at_3_pct",
        "error_count",
    ]

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for mode in ("zero_shot", "rag_only", "agent_tools"):
            stats = summary_by_mode.get(mode, {})
            writer.writerow(
                {
                    "mode": mode,
                    "mode_label": MODE_LABELS.get(mode, mode),
                    "evaluated_samples": results.get("evaluated_samples", 0),
                    "avg_fact_coverage": stats.get("avg_fact_coverage", 0.0),
                    "fact_coverage_regulasi_2025_2026": stats.get(
                        "fact_coverage_regulasi_2025_2026", 0.0
                    ),
                    "fact_coverage_legalitas": stats.get("fact_coverage_legalitas", 0.0),
                    "numerical_accuracy_pct": stats.get("numerical_accuracy_pct", 0.0),
                    "citation_rate_pct": stats.get("citation_rate_pct", 0.0),
                    "avg_latency_seconds": stats.get("avg_latency_seconds", 0.0),
                    "overall_score_pct": stats.get("overall_score_pct", 0.0),
                    "tfidf_recall_at_3_pct": tfidf_recall if tfidf_recall is not None else "",
                    "faiss_recall_at_3_pct": faiss_recall if faiss_recall is not None else "",
                    "error_count": stats.get("error_count", 0),
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Jalankan evaluasi empiris 3-konfigurasi LabaGuard UMKM pada eval_dataset_v2.json."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Batasi jumlah soal uji (stratifikasi lintas kategori). Default: seluruh dataset.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/eval_dataset_v2.json",
        help="Jalur file dataset evaluasi JSON.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Direktori tujuan penulisan eval_results.json dan eval_summary.csv.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.8,
        help="Jeda antar panggilan API dalam detik untuk menghindari rate limit.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help="Nama model Gemini yang dievaluasi.",
    )
    args = parser.parse_args()

    load_env_file([Path(".env"), PROJECT_ROOT / ".env"])
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print(
            "ERROR: GEMINI_API_KEY tidak ditemukan. "
            "Silakan isi GEMINI_API_KEY di file .env atau environment variable sebelum menjalankan evaluasi live.",
            file=sys.stderr,
        )
        return 1

    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = PROJECT_ROOT / dataset_path
    if not dataset_path.exists():
        print(f"ERROR: Dataset tidak ditemukan: {dataset_path}", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    kb_dir = PROJECT_ROOT / "data" / "knowledge_base"
    index_dir = PROJECT_ROOT / "data" / "faiss_umkm_index"

    print(f"Memuat retriever TF-IDF dan FAISS dari {kb_dir}...", flush=True)
    tfidf_retriever = HybridRAGRetriever(
        kb_dir=kb_dir,
        index_dir=index_dir,
        prefer_faiss=False,
    )
    faiss_retriever = HybridRAGRetriever(
        kb_dir=kb_dir,
        index_dir=index_dir,
        api_key=api_key,
        prefer_faiss=True,
    )
    print(f"Backend retriever aktif: {faiss_retriever.active_backend}", flush=True)
    if faiss_retriever.fallback_reason:
        print(f"Catatan retriever: {faiss_retriever.fallback_reason}", flush=True)

    agent = LabaGuardAgent(
        retriever=faiss_retriever,
        api_key=api_key,
        model_name=args.model,
    )

    call_counter = {"calls": 0, "questions": 0}

    def zero_shot_fn(q: str) -> AgentChatResponse:
        call_counter["questions"] += 1
        print(
            f"[{call_counter['questions']}] Menguji: {q[:72]}...",
            flush=True,
        )
        return _invoke_with_rate_guard(agent, q, "zero_shot", args.delay, call_counter)

    def rag_fn(q: str) -> AgentChatResponse:
        return _invoke_with_rate_guard(agent, q, "rag_only", args.delay, call_counter)

    def agent_fn(q: str) -> AgentChatResponse:
        return _invoke_with_rate_guard(agent, q, "agent_tools", args.delay, call_counter)

    print(
        f"Memulai evaluasi 3-konfigurasi (model: {args.model}, dataset: {dataset_path.name}, limit: {args.limit})...",
        flush=True,
    )
    results = evaluate_three_way_comparison(
        dataset_path=dataset_path,
        zero_shot_fn=zero_shot_fn,
        rag_fn=rag_fn,
        agent_fn=agent_fn,
        tfidf_retriever=tfidf_retriever,
        faiss_retriever=faiss_retriever,
        max_samples=args.limit,
    )

    results["metadata"] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": args.model,
        "dataset_path": str(dataset_path.relative_to(PROJECT_ROOT))
        if dataset_path.is_relative_to(PROJECT_ROOT)
        else str(dataset_path),
        "retriever_backend": faiss_retriever.active_backend,
        "fallback_reason": faiss_retriever.fallback_reason,
    }

    json_path = output_dir / "eval_results.json"
    csv_path = output_dir / "eval_summary.csv"
    json_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_summary_csv(results, csv_path)

    print("\n=== RINGKASAN EVALUASI 3-KONFIGURASI ===")
    for mode in ("zero_shot", "rag_only", "agent_tools"):
        s = results["summary_by_mode"][mode]
        print(
            f"- {MODE_LABELS[mode]}: "
            f"Overall={s['overall_score_pct']:.2f}% | "
            f"FactCov={s['avg_fact_coverage']*100:.2f}% | "
            f"NumAcc={s['numerical_accuracy_pct']:.2f}% | "
            f"Citation={s['citation_rate_pct']:.2f}% | "
            f"Latency={s['avg_latency_seconds']:.2f}s"
        )
    print(f"\nHasil JSON tersimpan di: {json_path}")
    print(f"Ringkasan CSV tersimpan di: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
