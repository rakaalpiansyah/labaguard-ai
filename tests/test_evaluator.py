import json
from pathlib import Path
import tempfile
import unittest

from src.agent import AgentChatResponse
from src.chatbot import UMKMChatbot
from src.evaluator import (
    check_has_citation,
    compute_keyword_coverage,
    evaluate_numerical_accuracy,
    evaluate_retrieval_dataset,
    evaluate_three_way_comparison,
    extract_numeric_candidates,
    load_evaluation_results,
    run_comparative_evaluation,
)
from src.knowledge_base import load_knowledge_base, UMKMRetriever
from src.rag_engine import RagChunk
from scripts.generate_poster_charts import generate_charts


class MockModels:
    def generate_content(self, model, contents, config=None):
        class Resp:
            text = (
                "Batas omzet bebas pajak bagi Wajib Pajak Orang Pribadi adalah Rp500 juta "
                "menurut PP 55 Tahun 2022. Izin NIB dapat diperoleh secara gratis di OSS RBA."
            )
        return Resp()


class MockClient:
    def __init__(self):
        self.models = MockModels()


class TestEvaluator(unittest.TestCase):
    def setUp(self):
        self.kb_chunks = load_knowledge_base(Path("data/knowledge_base"))
        self.retriever = UMKMRetriever(self.kb_chunks)
        self.dataset_path = Path("data/eval_dataset.json")

    def test_compute_keyword_coverage(self):
        text = "Sesuai PP 55 Tahun 2022, batas omzet bebas pajak adalah Rp500 juta untuk orang pribadi."
        keywords = ["500 juta", "PP 55", "NIB"]
        score = compute_keyword_coverage(text, keywords)
        self.assertEqual(round(score, 2), 0.67)

        score_zero = compute_keyword_coverage("Teks acak tanpa kata kunci", keywords)
        self.assertEqual(score_zero, 0.0)

    def test_evaluate_retrieval_dataset(self):
        results = evaluate_retrieval_dataset(self.retriever, self.dataset_path, top_k=3)
        self.assertEqual(results["total_questions"], 20)
        self.assertGreaterEqual(results["recall_at_k"], 0.85)
        self.assertIn("category_breakdown", results)
        self.assertEqual(len(results["details"]), 20)

    def test_run_comparative_evaluation(self):
        bot = UMKMChatbot(retriever=self.retriever, client=MockClient())
        comp_report = run_comparative_evaluation(bot, self.dataset_path, max_samples=3)
        self.assertEqual(comp_report["evaluated_samples"], 3)
        self.assertIn("rag_summary", comp_report)
        self.assertIn("zero_shot_summary", comp_report)
        self.assertGreaterEqual(comp_report["rag_summary"]["avg_fact_coverage"], 0.0)

    def test_extract_and_evaluate_numerical_accuracy(self):
        sample_text = (
            "Laba bersih Anda adalah Rp15.550 dan harga jual minimal Rp22.126,44 "
            "dengan batas diskon aman 44,68%."
        )
        candidates = extract_numeric_candidates(sample_text)
        self.assertIn(15550.0, candidates)
        self.assertIn(22126.44, candidates)
        self.assertIn(44.68, candidates)

        # Sentence-ending period and standard/English formatting
        self.assertIn(15550.0, extract_numeric_candidates("Laba bersih Rp15.550."))
        self.assertIn(22126.44, extract_numeric_candidates("15550 / 22126.44"))
        self.assertIn(15550.0, extract_numeric_candidates("15550 / 22126.44"))

        # Negative number formats
        for neg_text in ("-Rp2.700", "-2700", "-2.700,00", "Rp-2,700.00"):
            self.assertIn(-2700.0, extract_numeric_candidates(neg_text))

        expected = {
            "net_profit": 15550.0,
            "min_breakeven_price": 22126.44,
            "max_safe_discount_pct": 44.68,
        }
        res_pass = evaluate_numerical_accuracy(sample_text, expected)
        self.assertTrue(res_pass["passed"])
        self.assertEqual(res_pass["matched_count"], 3)
        self.assertEqual(res_pass["total_metrics"], 3)
        self.assertIn("net_profit", res_pass["details"])

        res_neg = evaluate_numerical_accuracy(
            "Produk merugi -Rp2.700,00 dengan harga impas Rp43.195,27 dan diskon aman 0,0%.",
            {
                "net_profit": -2700.0,
                "min_breakeven_price": 43195.27,
                "max_safe_discount_pct": 0.0,
            },
        )
        self.assertTrue(res_neg["passed"])

        res_fail = evaluate_numerical_accuracy("Laba bersih Anda adalah Rp99.000.", expected)
        self.assertFalse(res_fail["passed"])
        self.assertEqual(res_fail["matched_count"], 0)

    def test_three_way_comparison_structure(self):
        self.assertTrue(
            check_has_citation(
                "Penjelasan pajak merujuk dokumen resmi.",
                "04_pajak_umkm_pp20_2026_pmk37_2025.md",
                retrieved_sources=["04_pajak_umkm_pp20_2026_pmk37_2025.md (PP 20/2026)"],
            )
        )
        self.assertFalse(
            check_has_citation(
                "Penjelasan singkat tanpa sumber.",
                "04_pajak_umkm_pp20_2026_pmk37_2025.md",
                retrieved_sources=[],
            )
        )

        dataset_v2_path = Path("data/eval_dataset_v2.json")
        v2_items = {item["question"]: item for item in json.loads(dataset_v2_path.read_text(encoding="utf-8"))}

        def mock_zero_shot(q: str) -> AgentChatResponse:
            return AgentChatResponse(
                answer="Jawaban umum tanpa konteks regulasi atau kalkulator.",
                mode="zero_shot",
                retrieved_chunks=[],
                citations=[],
                latency_seconds=0.45,
            )

        def mock_rag(q: str) -> AgentChatResponse:
            item = v2_items[q]
            src = item["expected_source"]
            kws = " ".join(item.get("required_keywords", []))
            return AgentChatResponse(
                answer=f"Berdasarkan {src}: {kws}.",
                mode="rag_only",
                retrieved_chunks=[
                    RagChunk(
                        chunk_id="c1",
                        source_file=src,
                        section_title="Bagian Resmi",
                        content=kws,
                        score=0.9,
                        backend="faiss",
                    )
                ],
                citations=[f"{src} (Bagian Resmi)"],
                latency_seconds=0.85,
            )

        def mock_agent(q: str) -> AgentChatResponse:
            item = v2_items[q]
            src = item["expected_source"]
            if item["category"] == "SIMULASI_PROFIT":
                m = item["expected_metrics"]
                ans = (
                    f"Laba bersih Rp{m['net_profit']:,.2f}, harga impas minimal "
                    f"Rp{m['min_breakeven_price']:,.2f}, batas diskon aman {m['max_safe_discount_pct']}%."
                )
            else:
                kws = " ".join(item.get("required_keywords", []))
                ans = f"Berdasarkan {src}: {kws}."
            return AgentChatResponse(
                answer=ans,
                mode="agent_tools",
                retrieved_chunks=[
                    RagChunk(
                        chunk_id="c1",
                        source_file=src,
                        section_title="Bagian Resmi",
                        content="Konteks terverifikasi",
                        score=0.95,
                        backend="faiss",
                    )
                ],
                citations=[f"{src} (Bagian Resmi)"],
                latency_seconds=1.65,
            )

        report = evaluate_three_way_comparison(
            dataset_path=dataset_v2_path,
            zero_shot_fn=mock_zero_shot,
            rag_fn=mock_rag,
            agent_fn=mock_agent,
            tfidf_retriever=self.retriever,
            faiss_retriever=self.retriever,
            max_samples=6,
        )

        self.assertEqual(report["evaluated_samples"], 6)
        self.assertIn("summary_by_mode", report)
        for mode in ("zero_shot", "rag_only", "agent_tools"):
            self.assertIn(mode, report["summary_by_mode"])
            mode_summary = report["summary_by_mode"][mode]
            for key in (
                "avg_fact_coverage",
                "fact_coverage_regulasi_2025_2026",
                "fact_coverage_legalitas",
                "numerical_accuracy_pct",
                "citation_rate_pct",
                "avg_latency_seconds",
                "overall_score_pct",
            ):
                self.assertIn(key, mode_summary)

        self.assertEqual(report["summary_by_mode"]["agent_tools"]["numerical_accuracy_pct"], 100.0)
        self.assertGreater(
            report["summary_by_mode"]["agent_tools"]["overall_score_pct"],
            report["summary_by_mode"]["zero_shot"]["overall_score_pct"],
        )
        self.assertIn("retrieval_comparison", report)
        self.assertIn("tfidf", report["retrieval_comparison"])
        self.assertIn("faiss", report["retrieval_comparison"])
        self.assertIn("recall_at_3", report["retrieval_comparison"]["tfidf"])
        self.assertIn("recall_at_3", report["retrieval_comparison"]["faiss"])
        self.assertEqual(len(report["records"]), 6)

    def test_review_focus_load_evaluation_results_missing_or_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            missing_path = tmp_dir / "tidak_ada.json"
            self.assertIsNone(load_evaluation_results(missing_path))

            corrupt_path = tmp_dir / "corrupt.json"
            corrupt_path.write_text("{bukan json valid", encoding="utf-8")
            self.assertIsNone(load_evaluation_results(corrupt_path))

            list_path = tmp_dir / "list.json"
            list_path.write_text("[1, 2, 3]", encoding="utf-8")
            self.assertIsNone(load_evaluation_results(list_path))

            valid_path = tmp_dir / "valid.json"
            valid_path.write_text(json.dumps({"evaluated_samples": 3}), encoding="utf-8")
            loaded = load_evaluation_results(valid_path)
            self.assertIsInstance(loaded, dict)
            self.assertEqual(loaded["evaluated_samples"], 3)

    def test_generate_poster_charts_in_tempdir(self):
        mock_results = {
            "evaluated_samples": 30,
            "summary_by_mode": {
                "zero_shot": {
                    "avg_fact_coverage": 0.42,
                    "fact_coverage_regulasi_2025_2026": 0.31,
                    "fact_coverage_legalitas": 0.53,
                    "numerical_accuracy_pct": 20.0,
                    "citation_rate_pct": 0.0,
                    "avg_latency_seconds": 0.9,
                    "overall_score_pct": 34.7,
                },
                "rag_only": {
                    "avg_fact_coverage": 0.84,
                    "fact_coverage_regulasi_2025_2026": 0.82,
                    "fact_coverage_legalitas": 0.86,
                    "numerical_accuracy_pct": 40.0,
                    "citation_rate_pct": 95.0,
                    "avg_latency_seconds": 1.4,
                    "overall_score_pct": 69.3,
                },
                "agent_tools": {
                    "avg_fact_coverage": 0.91,
                    "fact_coverage_regulasi_2025_2026": 0.9,
                    "fact_coverage_legalitas": 0.92,
                    "numerical_accuracy_pct": 100.0,
                    "citation_rate_pct": 95.0,
                    "avg_latency_seconds": 2.6,
                    "overall_score_pct": 94.0,
                },
            },
            "retrieval_comparison": {
                "tfidf": {"recall_at_3": 0.9},
                "faiss": {"recall_at_3": 0.95},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mock_json = tmp_dir / "eval_results.json"
            mock_json.write_text(json.dumps(mock_results), encoding="utf-8")
            out_dir = tmp_dir / "charts"

            paths = generate_charts(results_path=mock_json, output_dir=out_dir)
            expected_files = [
                out_dir / "chart_accuracy_comparison.svg",
                out_dir / "chart_accuracy_comparison.png",
                out_dir / "chart_tradeoff_latency.svg",
                out_dir / "chart_tradeoff_latency.png",
            ]
            for fpath in expected_files:
                self.assertTrue(fpath.exists(), f"Missing chart file: {fpath}")
                self.assertGreater(fpath.stat().st_size, 0, f"Empty chart file: {fpath}")

            self.assertEqual(len(paths), 4)
            svg_text = (out_dir / "chart_accuracy_comparison.svg").read_text(encoding="utf-8")
            self.assertIn("<svg", svg_text)
            self.assertNotIn("\u2014", svg_text)

    def test_poster_chart_contrast_and_malformed_summary_validation(self):
        import re

        valid_results = {
            "summary_by_mode": {
                "zero_shot": {
                    "fact_coverage_regulasi_2025_2026": 0.31,
                    "fact_coverage_legalitas": 0.53,
                    "numerical_accuracy_pct": 20.0,
                    "avg_latency_seconds": 0.9,
                    "overall_score_pct": 34.7,
                },
                "rag_only": {
                    "fact_coverage_regulasi_2025_2026": 0.82,
                    "fact_coverage_legalitas": 0.86,
                    "numerical_accuracy_pct": 40.0,
                    "avg_latency_seconds": 1.4,
                    "overall_score_pct": 69.3,
                },
                "agent_tools": {
                    "fact_coverage_regulasi_2025_2026": 0.90,
                    "fact_coverage_legalitas": 0.92,
                    "numerical_accuracy_pct": 100.0,
                    "avg_latency_seconds": 2.6,
                    "overall_score_pct": 94.0,
                },
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            valid_json = tmp_dir / "valid_eval.json"
            valid_json.write_text(json.dumps(valid_results), encoding="utf-8")
            out_dir = tmp_dir / "charts"
            paths = generate_charts(results_path=valid_json, output_dir=out_dir)

            tradeoff_svg = paths["tradeoff_svg"].read_text(encoding="utf-8")
            match = re.search(
                r'<text[^>]*style="([^"]*)"[^>]*>Ambang Baseline Zero-Shot',
                tradeoff_svg,
            )
            self.assertIsNotNone(match, "Baseline reference label not found in SVG")
            style_attr = match.group(1).lower()
            self.assertIn("#b45309", style_attr)
            self.assertNotIn("#d97706", style_attr)

            for bad_payload in (
                {"summary_by_mode": None},
                {"summary_by_mode": []},
                {"summary_by_mode": ["zero_shot", "rag_only", "agent_tools"]},
                {"summary_by_mode": {"zero_shot": None, "rag_only": {}, "agent_tools": {}}},
            ):
                bad_json = tmp_dir / "bad_eval.json"
                bad_json.write_text(json.dumps(bad_payload), encoding="utf-8")
                with self.assertRaises(ValueError):
                    generate_charts(results_path=bad_json, output_dir=out_dir)


if __name__ == "__main__":
    unittest.main()
