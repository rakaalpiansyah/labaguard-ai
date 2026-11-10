from pathlib import Path
import unittest
from src.knowledge_base import load_knowledge_base, UMKMRetriever
from src.calculator import HPPCalculationInput, calculate_hpp_and_bep
from src.chatbot import UMKMChatbot, ChatResponse


class DummyModels:
    def generate_content(self, model, contents, config=None):
        class Resp:
            text = f"Simulasi respons terverifikasi untuk model {model}."
        return Resp()


class DummyClient:
    def __init__(self):
        self.models = DummyModels()


class TestChatbot(unittest.TestCase):
    def setUp(self):
        self.chunks = load_knowledge_base(Path("data/knowledge_base"))
        self.retriever = UMKMRetriever(self.chunks)
        self.dummy_client = DummyClient()
        self.bot = UMKMChatbot(
            retriever=self.retriever,
            client=self.dummy_client,
            model_name="gemini-2.5-flash"
        )

    def test_chatbot_rag_mode(self):
        response = self.bot.ask("Bagaimana cara mendaftar sertifikasi halal gratis SEHATI?", use_rag=True, top_k=3)
        self.assertIsInstance(response, ChatResponse)
        self.assertEqual(response.mode, "rag")
        self.assertEqual(len(response.retrieved_chunks), 3)
        self.assertIn("KONTEKS DOKUMEN RESMI UMKM", response.prompt_used)
        self.assertIn("Simulasi respons", response.answer)
        self.assertGreaterEqual(response.latency_seconds, 0.0)

    def test_chatbot_zero_shot_mode(self):
        response = self.bot.ask("Bagaimana cara mendaftar sertifikasi halal gratis SEHATI?", use_rag=False)
        self.assertEqual(response.mode, "zero_shot")
        self.assertEqual(len(response.retrieved_chunks), 0)
        self.assertNotIn("KONTEKS DOKUMEN RESMI UMKM", response.prompt_used)
        self.assertIn("Simulasi respons", response.answer)

    def test_chatbot_empty_question(self):
        response = self.bot.ask("     ")
        self.assertIn("Silakan masukkan pertanyaan", response.answer)
        self.assertEqual(len(response.retrieved_chunks), 0)

    def test_chatbot_financial_analysis(self):
        inp = HPPCalculationInput(
            product_name="Kue Nastar Wisman",
            raw_material_cost=400_000,
            direct_labor_cost=100_000,
            overhead_variable_cost=50_000,
            production_units=50,
            fixed_monthly_cost=1_000_000,
            selling_price_per_unit=25_000,
        )
        calc_res = calculate_hpp_and_bep(inp)
        response = self.bot.analyze_financials(calc_res)
        self.assertEqual(response.mode, "financial_analysis")
        self.assertIn("Kue Nastar Wisman", response.prompt_used)
        self.assertIn("Simulasi respons", response.answer)


if __name__ == "__main__":
    unittest.main()
