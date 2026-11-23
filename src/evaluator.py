import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.agent import AgentChatResponse
from src.chatbot import UMKMChatbot
from src.knowledge_base import UMKMRetriever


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


_NUMBER_CANDIDATE_RE = re.compile(
    r"(?:(?<![\dA-Za-z])(?P<lead_neg>-)(?P<neg_rp>Rp\.?[ \t]*)?"
    r"|(?P<rp_neg>Rp\.?[ \t]*-)"
    r"|(?P<rp_only>Rp\.?[ \t]*))?"
    r"(?P<num>\d[\d.,]*)(?P<pct>%?)"
)


def _parse_localized_number(
    raw_num: str,
    has_rp: bool,
    has_pct: bool,
) -> Optional[float]:
    """Parse Indonesian or standard decimal/thousand number strings into float."""
    cleaned = raw_num.rstrip(".,")
    if not cleaned:
        return None

    has_dot = "." in cleaned
    has_comma = "," in cleaned

    if has_dot and has_comma:
        if cleaned.rfind(",") > cleaned.rfind("."):
            if cleaned.count(",") != 1 or not re.fullmatch(r"\d+(?:\.\d{3})*,\d+", cleaned):
                return None
            normalized = cleaned.replace(".", "").replace(",", ".")
        else:
            if cleaned.count(".") != 1 or not re.fullmatch(r"\d+(?:,\d{3})*\.\d+", cleaned):
                return None
            normalized = cleaned.replace(",", "")
        try:
            return float(normalized)
        except ValueError:
            return None

    if has_dot:
        if re.fullmatch(r"\d{1,3}(?:\.\d{3}){2,}", cleaned):
            return float(cleaned.replace(".", ""))
        if not has_pct and re.fullmatch(r"[1-9]\d{0,2}\.\d{3}", cleaned):
            return float(cleaned.replace(".", ""))
        if cleaned.count(".") == 1:
            return float(cleaned)
        return None

    if has_comma:
        if re.fullmatch(r"\d{1,3}(?:,\d{3}){2,}", cleaned):
            return float(cleaned.replace(",", ""))
        if has_rp and not has_pct and re.fullmatch(r"[1-9]\d{0,2},\d{3}", cleaned):
            return float(cleaned.replace(",", ""))
        if cleaned.count(",") == 1:
            return float(cleaned.replace(",", "."))
        return None

    return float(cleaned)


def extract_numeric_candidates(text: str) -> List[float]:
    """Extract numeric candidates from Indonesian Rupiah, percentage, and standard numbers."""
    if not text or not isinstance(text, str):
        return []

    candidates: List[float] = []
    for match in _NUMBER_CANDIDATE_RE.finditer(text):
        is_negative = bool(match.group("lead_neg") or match.group("rp_neg"))
        has_rp = bool(
            match.group("neg_rp") or match.group("rp_neg") or match.group("rp_only")
        )
        has_pct = bool(match.group("pct"))
        parsed = _parse_localized_number(match.group("num"), has_rp=has_rp, has_pct=has_pct)
        if parsed is None:
            continue
        value = -parsed if is_negative and parsed != 0.0 else parsed
        candidates.append(0.0 if value == 0.0 else value)
    return candidates


def evaluate_numerical_accuracy(
    answer: str,
    expected_metrics: Dict[str, float],
    tolerance_rel: float = 0.01,
) -> Dict[str, Any]:
    """Check whether every expected metric appears in answer within relative tolerance."""
    candidates = extract_numeric_candidates(answer)
    total_metrics = len(expected_metrics)
    matched_count = 0
    details: Dict[str, Dict[str, Any]] = {}

    for metric_name, raw_target in expected_metrics.items():
        target = float(raw_target)
        allowed_tol = max(0.05, abs(target) * tolerance_rel)

        best_candidate: Optional[float] = None
        best_diff: Optional[float] = None
        for cand in candidates:
            diff = abs(cand - target)
            if best_diff is None or diff < best_diff:
                best_diff = diff
                best_candidate = cand

        is_matched = best_diff is not None and best_diff <= allowed_tol
        if is_matched:
            matched_count += 1

        details[metric_name] = {
            "expected": target,
            "matched": is_matched,
            "matched_value": best_candidate if is_matched else None,
            "closest_candidate": best_candidate,
            "tolerance": round(allowed_tol, 4),
        }

    return {
        "passed": matched_count == total_metrics,
        "matched_count": matched_count,
        "total_metrics": total_metrics,
        "details": details,
    }


def check_has_citation(
    answer: str,
    expected_source: str,
    retrieved_sources: Optional[List[str]] = None,
) -> bool:
    """Verify whether the answer cites or is grounded in the expected document source."""
    if not answer or not answer.strip():
        return False

    lower_answer = answer.strip().lower()
    if lower_answer.startswith("gemini_api_key belum diatur") or lower_answer.startswith(
        "maaf, terjadi kendala"
    ):
        return False

    source_clean = (expected_source or "").strip().lower()
    source_stem = Path(source_clean).stem if source_clean else ""

    if source_clean and (
        source_clean in lower_answer or (source_stem and source_stem in lower_answer)
    ):
        return True

    if retrieved_sources:
        for src in retrieved_sources:
            src_lower = str(src or "").strip().lower()
            if not src_lower:
                continue
            if source_clean:
                if source_clean in src_lower or (source_stem and source_stem in src_lower):
                    return True
            elif (
                src_lower.startswith("http")
                or src_lower.endswith(".md")
                or src_lower.endswith(".pdf")
            ):
                return True

    return False


def _select_eval_items(
    data: List[Dict[str, Any]],
    max_samples: Optional[int],
) -> List[Dict[str, Any]]:
    """Select all items or take a stratified round-robin subset across categories."""
    if max_samples is None or max_samples >= len(data):
        return list(data)
    if max_samples <= 0:
        return []

    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for item in data:
        cat = str(item.get("category", "GENERAL"))
        buckets.setdefault(cat, []).append(item)

    selected: List[Dict[str, Any]] = []
    bucket_lists = list(buckets.values())
    idx = 0
    while len(selected) < max_samples:
        added_any = False
        for items in bucket_lists:
            if idx < len(items):
                selected.append(items[idx])
                added_any = True
                if len(selected) >= max_samples:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def _evaluate_retriever_recall(
    retriever: Any,
    non_sim_items: List[Dict[str, Any]],
    top_k: int = 3,
) -> Dict[str, Any]:
    total = len(non_sim_items)
    if total == 0:
        return {
            "total_questions": 0,
            "hits": 0,
            "recall_at_3": 0.0,
            "recall_at_3_pct": 0.0,
            "category_breakdown": {},
        }

    hits = 0
    cat_stats: Dict[str, Dict[str, int]] = {}
    for item in non_sim_items:
        cat = str(item.get("category", "GENERAL"))
        cat_stats.setdefault(cat, {"total": 0, "hits": 0})
        cat_stats[cat]["total"] += 1

        expected = item.get("expected_source", "")
        chunks = retriever.retrieve(item["question"], top_k=top_k)
        retrieved_files = [getattr(c, "source_file", "") for c in chunks]
        if expected and expected in retrieved_files:
            hits += 1
            cat_stats[cat]["hits"] += 1

    breakdown = {
        cat: {
            "total": st["total"],
            "hits": st["hits"],
            "recall_at_3": round(st["hits"] / st["total"], 4) if st["total"] > 0 else 0.0,
        }
        for cat, st in cat_stats.items()
    }
    result: Dict[str, Any] = {
        "total_questions": total,
        "hits": hits,
        "recall_at_3": round(hits / total, 4),
        "recall_at_3_pct": round((hits / total) * 100.0, 2),
        "category_breakdown": breakdown,
    }
    if hasattr(retriever, "active_backend"):
        result["active_backend"] = str(getattr(retriever, "active_backend"))
    return result


def evaluate_three_way_comparison(
    dataset_path: str | Path,
    zero_shot_fn: Callable[[str], AgentChatResponse],
    rag_fn: Callable[[str], AgentChatResponse],
    agent_fn: Callable[[str], AgentChatResponse],
    tfidf_retriever: Optional[Any] = None,
    faiss_retriever: Optional[Any] = None,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Run 3-way evaluation (zero_shot vs rag_only vs agent_tools) on eval_dataset_v2."""
    p = Path(dataset_path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset path {dataset_path} not found.")

    raw_data: List[Dict[str, Any]] = json.loads(p.read_text(encoding="utf-8"))
    selected_data = _select_eval_items(raw_data, max_samples=max_samples)

    mode_runners: Dict[str, Callable[[str], AgentChatResponse]] = {
        "zero_shot": zero_shot_fn,
        "rag_only": rag_fn,
        "agent_tools": agent_fn,
    }

    accumulators: Dict[str, Dict[str, Any]] = {
        mode: {
            "non_sim_coverages": [],
            "regulasi_coverages": [],
            "legalitas_coverages": [],
            "citation_hits": 0,
            "non_sim_count": 0,
            "num_passed": 0,
            "sim_count": 0,
            "latencies": [],
            "question_scores": [],
            "error_count": 0,
        }
        for mode in mode_runners
    }

    records: List[Dict[str, Any]] = []
    non_sim_items: List[Dict[str, Any]] = []

    for item in selected_data:
        question = item["question"]
        category = str(item.get("category", "GENERAL"))
        expected_source = str(item.get("expected_source", ""))
        is_sim = category == "SIMULASI_PROFIT" or "expected_metrics" in item
        if not is_sim:
            non_sim_items.append(item)

        mode_details: Dict[str, Dict[str, Any]] = {}
        for mode_name, runner_fn in mode_runners.items():
            resp = runner_fn(question)
            answer = getattr(resp, "answer", "") or ""
            latency = float(getattr(resp, "latency_seconds", 0.0) or 0.0)
            error_msg = getattr(resp, "error", None)
            has_error = bool(error_msg)

            retrieved_chunks = list(getattr(resp, "retrieved_chunks", []) or [])
            citations = list(getattr(resp, "citations", []) or [])
            tool_traces = list(getattr(resp, "tool_traces", []) or [])
            retrieved_sources = list(
                dict.fromkeys(
                    [getattr(c, "source_file", "") for c in retrieved_chunks] + citations
                )
            )

            acc = accumulators[mode_name]
            acc["latencies"].append(latency)
            if has_error:
                acc["error_count"] += 1

            if is_sim:
                expected_metrics = item.get("expected_metrics", {})
                if has_error:
                    num_eval = {
                        "passed": False,
                        "matched_count": 0,
                        "total_metrics": len(expected_metrics),
                        "details": {},
                    }
                else:
                    num_eval = evaluate_numerical_accuracy(answer, expected_metrics)

                passed_num = bool(num_eval["passed"])
                acc["sim_count"] += 1
                if passed_num:
                    acc["num_passed"] += 1
                acc["question_scores"].append(1.0 if passed_num else 0.0)

                mode_details[mode_name] = {
                    "answer": answer,
                    "latency_seconds": round(latency, 4),
                    "error": error_msg,
                    "numerical_eval": num_eval,
                    "tool_names": [getattr(t, "tool_name", "") for t in tool_traces],
                }
            else:
                fact_cov = (
                    0.0
                    if has_error
                    else compute_keyword_coverage(answer, item.get("required_keywords", []))
                )
                has_cit = (
                    False
                    if has_error
                    else check_has_citation(
                        answer,
                        expected_source,
                        retrieved_sources=retrieved_sources,
                    )
                )

                acc["non_sim_count"] += 1
                acc["non_sim_coverages"].append(fact_cov)
                if category == "REGULASI_2025_2026":
                    acc["regulasi_coverages"].append(fact_cov)
                elif category == "LEGALITAS_UMKM":
                    acc["legalitas_coverages"].append(fact_cov)
                if has_cit:
                    acc["citation_hits"] += 1
                acc["question_scores"].append(fact_cov)

                mode_details[mode_name] = {
                    "answer": answer,
                    "latency_seconds": round(latency, 4),
                    "error": error_msg,
                    "fact_coverage": fact_cov,
                    "has_citation": has_cit,
                    "citations": citations,
                    "retrieved_sources": [getattr(c, "source_file", "") for c in retrieved_chunks],
                    "tool_names": [getattr(t, "tool_name", "") for t in tool_traces],
                }

        records.append(
            {
                "id": item.get("id"),
                "category": category,
                "question": question,
                "expected_source": expected_source,
                "modes": mode_details,
            }
        )

    def _mean(values: List[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    summary_by_mode: Dict[str, Dict[str, Any]] = {}
    for mode_name, acc in accumulators.items():
        non_sim_n = acc["non_sim_count"]
        sim_n = acc["sim_count"]
        q_scores = acc["question_scores"]

        summary_by_mode[mode_name] = {
            "avg_fact_coverage": _mean(acc["non_sim_coverages"]),
            "fact_coverage_regulasi_2025_2026": _mean(acc["regulasi_coverages"]),
            "fact_coverage_legalitas": _mean(acc["legalitas_coverages"]),
            "numerical_accuracy_pct": (
                round((acc["num_passed"] / sim_n) * 100.0, 2) if sim_n > 0 else 0.0
            ),
            "citation_rate_pct": (
                round((acc["citation_hits"] / non_sim_n) * 100.0, 2) if non_sim_n > 0 else 0.0
            ),
            "avg_latency_seconds": _mean(acc["latencies"]),
            "overall_score_pct": (
                round((sum(q_scores) / len(q_scores)) * 100.0, 2) if q_scores else 0.0
            ),
            "non_sim_samples": non_sim_n,
            "sim_samples": sim_n,
            "numerical_passed_count": acc["num_passed"],
            "citation_hit_count": acc["citation_hits"],
            "error_count": acc["error_count"],
        }

    retrieval_comparison: Dict[str, Any] = {}
    if tfidf_retriever is not None:
        retrieval_comparison["tfidf"] = _evaluate_retriever_recall(
            tfidf_retriever, non_sim_items, top_k=3
        )
    if faiss_retriever is not None:
        retrieval_comparison["faiss"] = _evaluate_retriever_recall(
            faiss_retriever, non_sim_items, top_k=3
        )

    return {
        "evaluated_samples": len(selected_data),
        "summary_by_mode": summary_by_mode,
        "retrieval_comparison": retrieval_comparison,
        "records": records,
    }


def load_evaluation_results(
    results_path: str | Path = "results/eval_results.json",
) -> Optional[Dict[str, Any]]:
    """Safely load evaluation JSON dict, returning None if missing, unreadable, or corrupt."""
    if not results_path:
        return None
    p = Path(results_path)
    if not p.exists() or not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    return data
