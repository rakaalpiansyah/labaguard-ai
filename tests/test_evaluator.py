from pathlib import Path
import unittest
from src.knowledge_base import load_knowledge_base, UMKMRetriever
from src.chatbot import UMKMChatbot
from src.evaluator import compute_keyword_coverage, evaluate_retrieval_dataset, run_comparative_evaluation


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


if __name__ == "__main__":
    unittest.main()
