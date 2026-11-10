import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional

from src.knowledge_base import UMKMRetriever
from src.chatbot import UMKMChatbot


def compute_keyword_coverage(answer: str, required_keywords: List[str]) -> float:
    if not required_keywords:
        return 1.0
    if not answer or not answer.strip():
        return 0.0

    answer_lower = answer.lower()
    matched = 0
    for kw in required_keywords:
        kw_clean = kw.lower().strip()
        if re.search(r"\b" + re.escape(kw_clean) + r"\b", answer_lower) or kw_clean in answer_lower:
            matched += 1

    return round(matched / len(required_keywords), 4)


def evaluate_retrieval_dataset(
    retriever: UMKMRetriever,
    dataset_path: str | Path,
    top_k: int = 3,
) -> Dict[str, Any]:
    p = Path(dataset_path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset path {dataset_path} not found.")

    with open(p, "r", encoding="utf-8") as f:
        data: List[Dict[str, Any]] = json.load(f)

    total = len(data)
    if total == 0:
        return {
            "total_questions": 0,
            "recall_at_k": 0.0,
            "category_breakdown": {},
            "details": [],
        }

    hits = 0
    category_stats: Dict[str, Dict[str, int]] = {}
    details: List[Dict[str, Any]] = []

    for item in data:
        cat = item.get("category", "GENERAL")
        if cat not in category_stats:
            category_stats[cat] = {"total": 0, "hits": 0}
        category_stats[cat]["total"] += 1

        expected = item.get("expected_source", "")
        retrieved = retriever.retrieve(item["question"], top_k=top_k)
        retrieved_files = [c.source_file for c in retrieved]

        is_hit = expected in retrieved_files
        if is_hit:
            hits += 1
            category_stats[cat]["hits"] += 1

        details.append(
            {
                "id": item.get("id"),
                "category": cat,
                "question": item["question"],
                "expected_source": expected,
                "retrieved_sources": retrieved_files,
                "top_score": retrieved[0].score if retrieved else 0.0,
                "hit": is_hit,
            }
        )

    category_breakdown = {}
    for cat, stats in category_stats.items():
        recall = round(stats["hits"] / stats["total"], 4) if stats["total"] > 0 else 0.0
        category_breakdown[cat] = {
            "total": stats["total"],
            "hits": stats["hits"],
            "recall": recall,
        }

    return {
        "total_questions": total,
        "hits": hits,
        "recall_at_k": round(hits / total, 4),
        "top_k": top_k,
        "category_breakdown": category_breakdown,
        "details": details,
    }


def run_comparative_evaluation(
    bot: UMKMChatbot,
    dataset_path: str | Path,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    p = Path(dataset_path)
    with open(p, "r", encoding="utf-8") as f:
        data: List[Dict[str, Any]] = json.load(f)

    if max_samples is not None:
        data = data[:max_samples]

    rag_latencies: List[float] = []
    rag_coverages: List[float] = []
    zs_latencies: List[float] = []
    zs_coverages: List[float] = []
    comparison_records: List[Dict[str, Any]] = []

    for item in data:
        q = item["question"]
        kws = item.get("required_keywords", [])

        # RAG run
        rag_resp = bot.ask(q, use_rag=True, top_k=3)
        rag_cov = compute_keyword_coverage(rag_resp.answer, kws)
        rag_latencies.append(rag_resp.latency_seconds)
        rag_coverages.append(rag_cov)

        # Zero-Shot run
        zs_resp = bot.ask(q, use_rag=False)
        zs_cov = compute_keyword_coverage(zs_resp.answer, kws)
        zs_latencies.append(zs_resp.latency_seconds)
        zs_coverages.append(zs_cov)

        comparison_records.append(
            {
                "id": item.get("id"),
                "category": item.get("category"),
                "question": q,
                "rag_coverage": rag_cov,
                "rag_latency": rag_resp.latency_seconds,
                "zero_shot_coverage": zs_cov,
                "zero_shot_latency": zs_resp.latency_seconds,
            }
        )

    n = len(data)
    rag_summary = {
        "avg_fact_coverage": round(sum(rag_coverages) / n, 4) if n > 0 else 0.0,
        "avg_latency_seconds": round(sum(rag_latencies) / n, 4) if n > 0 else 0.0,
    }
    zs_summary = {
        "avg_fact_coverage": round(sum(zs_coverages) / n, 4) if n > 0 else 0.0,
        "avg_latency_seconds": round(sum(zs_latencies) / n, 4) if n > 0 else 0.0,
    }

    return {
        "evaluated_samples": n,
        "rag_summary": rag_summary,
        "zero_shot_summary": zs_summary,
        "records": comparison_records,
    }
