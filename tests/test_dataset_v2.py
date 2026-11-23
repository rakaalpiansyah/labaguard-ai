import json
from pathlib import Path
import unittest

from src.knowledge_base import load_knowledge_base, UMKMRetriever


KB_DIR = Path("data/knowledge_base")
EVAL_V1_PATH = Path("data/eval_dataset.json")
EVAL_V2_PATH = Path("data/eval_dataset_v2.json")

EXPECTED_KB_FILES = {
    "01_panduan_nib_oss.md",
    "02_sertifikasi_halal_bpjph.md",
    "03_izin_edar_spp_irt.md",
    "04_pajak_umkm_pp20_2026_pmk37_2025.md",
    "05_strategi_hpp_margin_marketplace.md",
}

REMOVED_KB_FILES = {
    "04_pajak_dan_keuangan_umkm.md",
    "05_strategi_hpp_dan_pemasaran.md",
}

REQUIRED_CALC_INPUT_KEYS = {
    "product_name",
    "hpp_per_unit",
    "selling_price",
    "admin_pct",
    "promo_pct",
    "fixed_fee_per_order",
    "seller_voucher_rupiah",
    "apply_pph22_05_pct",
    "target_margin_pct",
    "fixed_monthly_cost",
}

REQUIRED_EXPECTED_METRIC_KEYS = {
    "net_profit",
    "min_breakeven_price",
    "max_safe_discount_pct",
}


def _compute_expected_metrics(calc_input: dict) -> dict:
    hpp = float(calc_input["hpp_per_unit"])
    selling_price = float(calc_input["selling_price"])
    admin_pct = float(calc_input["admin_pct"])
    promo_pct = float(calc_input["promo_pct"])
    fixed_fee = float(calc_input["fixed_fee_per_order"])
    seller_voucher = float(calc_input["seller_voucher_rupiah"])
    apply_pph22 = bool(calc_input["apply_pph22_05_pct"])

    effective_price = selling_price - seller_voucher
    marketplace_fee = effective_price * ((admin_pct + promo_pct) / 100.0) + fixed_fee
    pph22_tax = effective_price * 0.005 if apply_pph22 else 0.0
    net_payout = effective_price - marketplace_fee - pph22_tax
    net_profit = round(net_payout - hpp, 2)

    total_variable_pct = (admin_pct + promo_pct + (0.5 if apply_pph22 else 0.0)) / 100.0
    unrounded_min_breakeven = (hpp + fixed_fee) / (1.0 - total_variable_pct)
    min_breakeven_price = round(unrounded_min_breakeven, 2)

    if seller_voucher == 0:
        max_safe_discount_pct = max(
            0.0, round((1.0 - unrounded_min_breakeven / selling_price) * 100.0, 2)
        )
    else:
        max_safe_discount_pct = max(
            0.0,
            round(((effective_price - unrounded_min_breakeven) / selling_price) * 100.0, 2),
        )

    return {
        "net_profit": net_profit,
        "min_breakeven_price": min_breakeven_price,
        "max_safe_discount_pct": max_safe_discount_pct,
    }


class TestKnowledgeBase2026AndDatasetV2(unittest.TestCase):
    def test_knowledge_base_has_exact_five_updated_files(self):
        md_files = {p.name for p in KB_DIR.glob("*.md")}
        self.assertEqual(md_files, EXPECTED_KB_FILES)
        for old_name in REMOVED_KB_FILES:
            self.assertFalse((KB_DIR / old_name).exists())

    def test_knowledge_base_chunks_and_no_em_dash(self):
        chunks = load_knowledge_base(KB_DIR)
        self.assertGreaterEqual(len(chunks), 15)
        for p in sorted(KB_DIR.glob("*.md")):
            text = p.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", text, f"Em-dash found in {p.name}")

    def test_regulatory_facts_present_in_kb(self):
        pajak_text = (KB_DIR / "04_pajak_umkm_pp20_2026_pmk37_2025.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("37", pajak_text)
        self.assertIn("2025", pajak_text)
        self.assertIn("Pasal 22", pajak_text)
        self.assertIn("20", pajak_text)
        self.assertIn("2026", pajak_text)
        self.assertIn("PT Perorangan", pajak_text)
        self.assertIn("Koperasi", pajak_text)
        self.assertIn("500", pajak_text)
        self.assertIn("4,8", pajak_text)

        halal_text = (KB_DIR / "02_sertifikasi_halal_bpjph.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("2025", halal_text)
        self.assertIn("2026", halal_text)
        self.assertIn("SEHATI", halal_text)

        hpp_text = (KB_DIR / "05_strategi_hpp_margin_marketplace.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("Google Business Profile", hpp_text)
        self.assertIn("WhatsApp Business", hpp_text)
        self.assertIn("marketplace", hpp_text.lower())

    def test_eval_v1_updated_sources_and_no_em_dash(self):
        raw = EVAL_V1_PATH.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw)
        data = json.loads(raw)
        self.assertEqual(len(data), 20)
        for item in data:
            self.assertIn(item["expected_source"], EXPECTED_KB_FILES)
            if item["id"] in {"Q13", "Q14", "Q15", "Q16"}:
                self.assertEqual(
                    item["expected_source"], "04_pajak_umkm_pp20_2026_pmk37_2025.md"
                )
            if item["id"] in {"Q17", "Q18", "Q19", "Q20"}:
                self.assertEqual(
                    item["expected_source"], "05_strategi_hpp_margin_marketplace.md"
                )

    def test_eval_v2_schema_categories_and_formulas(self):
        self.assertTrue(EVAL_V2_PATH.exists(), "data/eval_dataset_v2.json missing")
        raw = EVAL_V2_PATH.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw)
        data = json.loads(raw)
        self.assertIsInstance(data, list)
        self.assertEqual(len(data), 30)

        ids = [item["id"] for item in data]
        self.assertEqual(len(set(ids)), 30)

        cat_counts = {}
        for item in data:
            for key in (
                "id",
                "category",
                "question",
                "expected_source",
                "required_keywords",
                "reference_answer",
            ):
                self.assertIn(key, item)

            self.assertTrue(item["question"].strip())
            self.assertTrue(item["reference_answer"].strip())
            self.assertIsInstance(item["required_keywords"], list)
            self.assertGreater(len(item["required_keywords"]), 0)

            cat = item["category"]
            cat_counts[cat] = cat_counts.get(cat, 0) + 1

            if cat in {"REGULASI_2025_2026", "LEGALITAS_UMKM"}:
                self.assertIn(item["expected_source"], EXPECTED_KB_FILES)
            elif cat == "SIMULASI_PROFIT":
                self.assertIn(
                    item["expected_source"],
                    {"05_strategi_hpp_margin_marketplace.md", ""},
                )
                self.assertIn("calc_input", item)
                self.assertIn("expected_metrics", item)
                self.assertEqual(set(item["calc_input"].keys()), REQUIRED_CALC_INPUT_KEYS)
                self.assertEqual(
                    set(item["expected_metrics"].keys()), REQUIRED_EXPECTED_METRIC_KEYS
                )
                computed = _compute_expected_metrics(item["calc_input"])
                for metric_key, expected_val in computed.items():
                    self.assertAlmostEqual(
                        item["expected_metrics"][metric_key],
                        expected_val,
                        places=2,
                        msg=f"Mismatch in {item['id']} metric {metric_key}",
                    )
            else:
                self.fail(f"Unexpected category: {cat}")

        self.assertEqual(
            cat_counts,
            {
                "REGULASI_2025_2026": 10,
                "LEGALITAS_UMKM": 10,
                "SIMULASI_PROFIT": 10,
            },
        )

    def test_eval_v2_retrieval_recall_for_rag_categories(self):
        chunks = load_knowledge_base(KB_DIR)
        retriever = UMKMRetriever(chunks)
        data = json.loads(EVAL_V2_PATH.read_text(encoding="utf-8"))
        rag_items = [
            item
            for item in data
            if item["category"] in {"REGULASI_2025_2026", "LEGALITAS_UMKM"}
        ]
        hits = 0
        for item in rag_items:
            retrieved_files = [
                c.source_file for c in retriever.retrieve(item["question"], top_k=3)
            ]
            if item["expected_source"] in retrieved_files:
                hits += 1
        recall = hits / len(rag_items)
        self.assertGreaterEqual(recall, 0.85, f"Recall@3 too low: {recall}")


if __name__ == "__main__":
    unittest.main()
