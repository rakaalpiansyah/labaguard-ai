# LabaGuard UMKM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Membangun LabaGuard UMKM secara lengkap untuk memenuhi Output 1 (AI Chatbot Agentic RAG dan Kalkulator Profit Anti-Rugi berbasis Streamlit) dan Output 2 (Eksperimen Evaluasi 3-Konfigurasi serta Poster Ilmiah siap cetak).

**Architecture:** Sistem menyatukan seluruh komponen praktikum `setup_and_verify.ipynb` dan `Langchain.ipynb` ke dalam modul terpisah: basis pengetahuan regulasi 2025 hingga 2026, mesin profit deterministik Python, retriever hibrida FAISS + fallback TF-IDF beserta ekstraktor PDF `PyMuPDF`, orkestrator `create_agent` (`gemini-3.1-flash-lite`) dengan empat `@tool`, skrip evaluasi empiris, antarmuka Streamlit 3-tab, serta poster ilmiah HTML/CSS siap cetak PDF.

**Tech Stack:** Python 3.14, `langchain==1.5.2`, `langchain-google-genai==4.5.2`, `langchain-text-splitters`, `langchain-community`, `faiss-cpu`, `PyMuPDF`, `ddgs`, `trafilatura`, `streamlit==1.67.0`, `pandas`, `matplotlib`, `pytest`.

**Spec:** [docs/superpowers/specs/2026-11-23-labaguard-umkm-design.md](../../specs/2026-11-23-labaguard-umkm-design.md) dan [DESIGN.md](../../../DESIGN.md)

## Global Constraints

- Bahasa pemrograman Python 3.14; seluruh pengujian otomatis dijalankan dengan `python -m pytest` (bukan `pytest` langsung di PATH).
- Model LLM default adalah `gemini-3.1-flash-lite` melalui `ChatGoogleGenerativeAI` dan embedding `models/gemini-embedding-001` melalui `GoogleGenerativeAIEmbeddings`.
- Seluruh dokumen regulasi dan aturan pajak wajib memakai ketentuan terbaru 2025 hingga 2026: PMK Nomor 37 Tahun 2025 (PPh Pasal 22 marketplace 0,5% dan surat pernyataan omzet di bawah Rp500 juta) serta PP Nomor 20 Tahun 2026 (perubahan PP 55/2022: PPh Final 0,5% permanen untuk Orang Pribadi dan PT Perorangan, dihapus untuk CV/PT biasa baru).
- Seluruh UI (`app.py`), grafik (`scripts/generate_poster_charts.py`), dan poster (`poster/poster_ilmiah_labaguard_umkm.html`) wajib mematuhi `DESIGN.md` (Warm Ivory `#FBF9F5`, Deep Emerald `#0F5132`, tanpa karakter em-dash `\u2014`, target sentuh minimal `44px`, kontras WCAG AA `>= 4.5:1`).
- Dilarang keras menampilkan angka evaluasi atau klaim performa buatan; metrik di Tab 3 dan Poster Ilmiah hanya boleh berasal dari file eksekusi nyata `results/eval_results.json`.

## Review Focus

1. Total persentase potongan marketplace plus pajak `>= 100%`, atau harga efektif setelah voucher penjual `<= 0`: harus memicu `ValueError` yang jelas alih-alih pembagian nol atau harga jual negatif (`tests/test_profit_engine.py`).
2. `GEMINI_API_KEY` kosong atau kuota `models/gemini-embedding-001` habis: retriever harus beralih otomatis ke TF-IDF lokal dan menandai `active_backend == "tfidf_fallback"` tanpa menjatuhkan aplikasi (`tests/test_rag_engine.py`).
3. Layanan `web_search` (`ddgs`) atau `open_url` (`trafilatura`) mengalami timeout, error HTTP, atau hasil kosong: tool harus mengembalikan pesan gagal yang terstruktur dan aman dibaca agent (`tests/test_agent.py`).
4. Pengguna mengunggah PDF rusak atau PDF hasil pindaian gambar tanpa teks terbaca: ekstraktor `PyMuPDF` harus melempar `ValueError` deskriptif dan antarmuka menampilkannya sebagai error state yang rapi (`tests/test_rag_engine.py`).
5. File `results/eval_results.json` belum ada atau rusak saat Tab 3 maupun generator grafik dibuka: loader evaluasi harus mengembalikan `None` sehingga UI menampilkan empty state jujur tanpa angka palsu (`tests/test_evaluator.py`).

---

## Peta Struktur File (File Structure)

| Jalur File | Aksi | Tanggung Jawab Tunggal |
| :--- | :--- | :--- |
| `data/knowledge_base/02_sertifikasi_halal_bpjph.md` | Modifikasi | Pembaruan kebijakan wajib halal BPJPH 2024 hingga 2026 dan jalur SEHATI. |
| `data/knowledge_base/04_pajak_umkm_pp20_2026_pmk37_2025.md` | Buat (ganti lama) | Panduan pajak UMKM PP 20/2026 dan pemotongan PPh 22 marketplace PMK 37/2025. |
| `data/knowledge_base/05_strategi_hpp_margin_marketplace.md` | Buat (ganti lama) | Rumus HPP, potongan biaya marketplace, harga jual minimum, batas diskon aman, dan BEP. |
| `data/eval_dataset.json` | Modifikasi | Penyelarasan nama file sumber dan soal pajak agar kompatibel dengan KB terbaru. |
| `data/eval_dataset_v2.json` | Buat | Dataset uji terstandar 30 soal (regulasi 2025-2026, legalitas, dan simulasi profit numerik). |
| `src/profit_engine.py` | Buat | Mesin hitung profit deterministik, gross-up harga minimum, batas diskon aman, BEP, dan preset kanal. |
| `src/rag_engine.py` | Buat | Loader Markdown + PDF (`PyMuPDF`), splitter (`RecursiveCharacterTextSplitter`), indeks FAISS, dan fallback TF-IDF. |
| `src/agent.py` | Buat | Orkestrator LangChain `create_agent` dengan 4 `@tool` serta dukungan mode `agent_tools`, `rag_only`, dan `zero_shot`. |
| `src/evaluator.py` | Modifikasi | Penambahan evaluasi akurasi numerik, sitasi, perbandingan 3 konfigurasi, dan loader hasil evaluasi aman. |
| `scripts/run_evaluation.py` | Buat | Skrip CLI untuk menjalankan pengujian empiris 3 konfigurasi pada `eval_dataset_v2.json`. |
| `scripts/generate_poster_charts.py` | Buat | Generator 2 grafik ilmiah SVG dan PNG 300 DPI color-blind-safe dari `results/eval_results.json`. |
| `notebooks/labaguard_end_to_end.ipynb` | Buat | Notebook terpadu demonstrasi pipeline, agent tools, dan evaluasi eksperimen. |
| `app.py` | Modifikasi total | Antarmuka Streamlit 3-tab sesuai `DESIGN.md` (Chat Agent + Upload PDF, Simulator Profit, Lab Evaluasi). |
| `requirements.txt` | Modifikasi | Daftar lengkap seluruh paket Python terpasang yang dibutuhkan proyek. |
| `poster/poster_ilmiah_labaguard_umkm.html` | Buat | Poster ilmiah 5 bagian siap cetak ukuran A1/A2 berbasis hasil pengujian nyata. |
| `README.md` | Buat | Dokumentasi singkat teknologi, alur kerja, cara instalasi, dan cara menjalankan pengujian. |
| `tests/test_*.py` | Buat & Modifikasi | Pengujian unit TDD untuk dataset v2, profit engine, rag engine, agent tools, dan evaluator. |

---

### Task 1: Basis Pengetahuan Regulasi 2025-2026 & Golden Evaluation Dataset v2

**Files:**
- Modify: `data/knowledge_base/02_sertifikasi_halal_bpjph.md`
- Create: `data/knowledge_base/04_pajak_umkm_pp20_2026_pmk37_2025.md` (remove `04_pajak_dan_keuangan_umkm.md`)
- Create: `data/knowledge_base/05_strategi_hpp_margin_marketplace.md` (remove `05_strategi_hpp_dan_pemasaran.md`)
- Modify: `data/eval_dataset.json`
- Create: `data/eval_dataset_v2.json`
- Test: `tests/test_dataset_v2.py`

**Interfaces:**
- Consumes: `src/knowledge_base.py` (`load_knowledge_base`) untuk memastikan struktur heading Markdown `## ` tetap terbaca oleh retriever lama maupun baru.
- Produces: `data/knowledge_base/*.md` (5 dokumen bersih) dan `data/eval_dataset_v2.json` berisi array 30 objek JSON dengan kunci `id`, `category`, `question`, `expected_source`, `required_keywords`, `reference_answer`, serta khusus kategori `SIMULASI_PROFIT` wajib memiliki `calc_input` (dict parameter `MarketplaceProfitInput`) dan `expected_metrics` (`net_profit`, `min_breakeven_price`, `max_safe_discount_pct`).

- [ ] **Step 1: Write the failing test in `tests/test_dataset_v2.py`**

```python
import json
from pathlib import Path
import unittest

class TestDatasetV2(unittest.TestCase):
    def test_dataset_v2_schema_and_counts(self):
        kb_files = {p.name for p in Path("data/knowledge_base").glob("*.md")}
        self.assertEqual(len(kb_files), 5)
        self.assertIn("04_pajak_umkm_pp20_2026_pmk37_2025.md", kb_files)
        self.assertIn("05_strategi_hpp_margin_marketplace.md", kb_files)

        data = json.loads(Path("data/eval_dataset_v2.json").read_text(encoding="utf-8"))
        self.assertEqual(len(data), 30)

        counts = {}
        for item in data:
            cat = item["category"]
            counts[cat] = counts.get(cat, 0) + 1
            self.assertIn("id", item)
            self.assertIn("question", item)
            self.assertIn("required_keywords", item)
            if item.get("expected_source"):
                self.assertIn(item["expected_source"], kb_files)
            if cat == "SIMULASI_PROFIT":
                self.assertIn("calc_input", item)
                self.assertIn("expected_metrics", item)
                for key in ("net_profit", "min_breakeven_price", "max_safe_discount_pct"):
                    self.assertIn(key, item["expected_metrics"])

        self.assertEqual(counts.get("REGULASI_2025_2026"), 10)
        self.assertEqual(counts.get("LEGALITAS_UMKM"), 10)
        self.assertEqual(counts.get("SIMULASI_PROFIT"), 10)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_dataset_v2.py -v`
Expected: FAIL with `AssertionError` or `FileNotFoundError` for `data/eval_dataset_v2.json`.

- [ ] **Step 3: Curate KB 2025-2026 files and write `data/eval_dataset_v2.json`**

Perbarui `02_sertifikasi_halal_bpjph.md` untuk menegaskan penahapan penegakan wajib halal 2024 hingga 2026 (makanan/minuman sudah wajib dan perluasan obat, kosmetik, barang gunaan). Ganti `04_pajak_dan_keuangan_umkm.md` dengan `04_pajak_umkm_pp20_2026_pmk37_2025.md` (memuat aturan lengkap PP Nomor 20 Tahun 2026 dan PMK Nomor 37 Tahun 2025), serta ganti `05_strategi_hpp_dan_pemasaran.md` dengan `05_strategi_hpp_margin_marketplace.md` (rumus HPP, gross-up harga jual minimum terhadap biaya admin/promo/PPh 22, batas diskon aman, dan BEP). Sesuaikan `expected_source` dan soal Q15 di `data/eval_dataset.json` agar tes lama tetap akurat terhadap PP 20/2026. Susun 30 soal uji di `data/eval_dataset_v2.json` di mana 10 nilai `expected_metrics` dihitung eksak sesuai rumus pada bagian 7.3 Spec.

- [ ] **Step 4: Run test suite to verify Task 1 passes and old tests stay green**

Run: `python -m pytest tests/test_dataset_v2.py tests/test_knowledge_base.py tests/test_evaluator.py -v`
Expected: PASS (semua test lulus tanpa error).

- [ ] **Step 5: Commit**

```bash
git add data/knowledge_base/ data/eval_dataset.json data/eval_dataset_v2.json tests/test_dataset_v2.py
git commit -m "feat: update 2025-2026 UMKM knowledge base and add 30-item eval dataset v2"
```

---

### Task 2: Deterministic Profit & Marketplace Pricing Engine (`src/profit_engine.py`)

**Files:**
- Create: `src/profit_engine.py`
- Test: `tests/test_profit_engine.py`

**Interfaces:**
- Consumes: Tidak ada dependensi internal wajib (tetap menjaga `src/calculator.py` terpisah agar `tests/test_calculator.py` utuh).
- Produces:
  - `MarketplaceProfitInput` (dataclass)
  - `MarketplaceProfitResult` (dataclass)
  - `CHANNEL_PRESETS: Dict[str, Dict[str, Any]]`
  - `calculate_marketplace_profit(data: MarketplaceProfitInput) -> MarketplaceProfitResult`
  - `format_profit_context(result: MarketplaceProfitResult) -> str`

- [ ] **Step 1: Write the failing tests in `tests/test_profit_engine.py`**

```python
import unittest
from src.profit_engine import (
    MarketplaceProfitInput,
    calculate_marketplace_profit,
    format_profit_context,
    CHANNEL_PRESETS,
)

class TestProfitEngine(unittest.TestCase):
    def test_profitable_marketplace_with_pph22(self):
        inp = MarketplaceProfitInput(
            product_name="Sambal Roa Kemasan",
            hpp_per_unit=18_000,
            selling_price=40_000,
            admin_pct=8.0,
            promo_pct=4.5,
            fixed_fee_per_order=1_250,
            seller_voucher_rupiah=0,
            apply_pph22_05_pct=True,
            target_margin_pct=25.0,
            fixed_monthly_cost=1_500_000,
        )
        res = calculate_marketplace_profit(inp)
        # total_var = 13% -> fee = 40000*0.125 + 1250 = 6250; pph22 = 200; payout = 33550; profit = 15550
        self.assertEqual(res.effective_price, 40_000.0)
        self.assertEqual(res.marketplace_fee, 6_250.0)
        self.assertEqual(res.pph22_tax, 200.0)
        self.assertEqual(res.net_profit, 15_550.0)
        self.assertEqual(res.profit_status, "PROFIT_AMAN")
        self.assertAlmostEqual(res.min_breakeven_price, 19_250 / 0.87, places=2)
        self.assertIsNotNone(res.recommended_price)
        self.assertGreater(res.max_safe_discount_pct, 0.0)
        self.assertAlmostEqual(res.bep_units_monthly, 1_500_000 / 15_550, places=2)

    def test_loss_after_marketplace_cuts_and_voucher(self):
        inp = MarketplaceProfitInput(
            product_name="Kaos Polos",
            hpp_per_unit=35_000,
            selling_price=45_000,
            admin_pct=10.0,
            promo_pct=5.0,
            fixed_fee_per_order=1_500,
            seller_voucher_rupiah=5_000,
            apply_pph22_05_pct=True,
            target_margin_pct=20.0,
            fixed_monthly_cost=1_000_000,
        )
        res = calculate_marketplace_profit(inp)
        self.assertEqual(res.profit_status, "RUGI")
        self.assertLess(res.net_profit, 0.0)
        self.assertEqual(res.max_safe_discount_pct, 0.0)
        self.assertIsNone(res.bep_units_monthly)
        self.assertIn("RUGI", format_profit_context(res))

    def test_thin_profit_status(self):
        inp = MarketplaceProfitInput(
            product_name="Keripik Pisang",
            hpp_per_unit=17_000,
            selling_price=20_000,
            admin_pct=5.0,
            promo_pct=0.0,
            fixed_fee_per_order=0.0,
        )
        res = calculate_marketplace_profit(inp)
        self.assertEqual(res.profit_status, "PROFIT_TIPIS")

    def test_review_focus_invalid_total_deduction_over_100_pct(self):
        inp = MarketplaceProfitInput(
            product_name="Produk Error",
            hpp_per_unit=10_000,
            selling_price=20_000,
            admin_pct=60.0,
            promo_pct=40.0,
            apply_pph22_05_pct=True,
        )
        with self.assertRaises(ValueError):
            calculate_marketplace_profit(inp)

    def test_review_focus_zero_effective_price_raises(self):
        inp = MarketplaceProfitInput(
            product_name="Gratis",
            hpp_per_unit=10_000,
            selling_price=15_000,
            seller_voucher_rupiah=15_000,
        )
        with self.assertRaises(ValueError):
            calculate_marketplace_profit(inp)

    def test_channel_presets_exist(self):
        self.assertGreaterEqual(len(CHANNEL_PRESETS), 3)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_profit_engine.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.profit_engine'`.

- [ ] **Step 3: Implement `src/profit_engine.py`**

Implementasikan `MarketplaceProfitInput`, `MarketplaceProfitResult`, `CHANNEL_PRESETS`, `calculate_marketplace_profit(data: MarketplaceProfitInput) -> MarketplaceProfitResult`, dan `format_profit_context(result: MarketplaceProfitResult) -> str` menggunakan rumus eksak pada Spec Bagian 7.3, validasi angka non-negatif, pembulatan 2 desimal yang konsisten, serta peringatan otomatis apabila margin tipis (`< 10%`) atau target margin melebihi batas kelayakan (`1 - total_variable_pct - target_margin_pct/100 <= 0`).

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_profit_engine.py tests/test_calculator.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/profit_engine.py tests/test_profit_engine.py
git commit -m "feat: add deterministic marketplace profit and anti-loss pricing engine"
```

---

### Task 3: Hybrid Vector RAG Engine (`src/rag_engine.py`) dengan FAISS, `PyMuPDF`, dan Fallback TF-IDF

**Files:**
- Create: `src/rag_engine.py`
- Test: `tests/test_rag_engine.py`

**Interfaces:**
- Consumes: `data/knowledge_base/*.md`, `langchain_text_splitters.RecursiveCharacterTextSplitter`, `langchain_community.vectorstores.FAISS`, `langchain_google_genai.GoogleGenerativeAIEmbeddings`, dan `pymupdf`.
- Produces:
  - `RagChunk` (dataclass: `chunk_id: str`, `source_file: str`, `section_title: str`, `content: str`, `score: float = 0.0`, `backend: str = "tfidf"`)
  - `extract_pdf_text(pdf_path: str | Path) -> str`
  - `load_markdown_and_pdf_documents(kb_dir: str | Path, extra_pdf_paths: Optional[List[str | Path]] = None) -> List[Document]`
  - `split_umkm_documents(documents: List[Document], chunk_size: int = 900, chunk_overlap: int = 150) -> List[Document]`
  - `HybridRAGRetriever(kb_dir: str | Path, index_dir: str | Path = "data/faiss_umkm_index", api_key: Optional[str] = None, embedding_model: Optional[Any] = None, prefer_faiss: bool = True)`
    - Properti: `active_backend: str`, `fallback_reason: Optional[str]`
    - Metode: `retrieve(self, query: str, top_k: int = 3) -> List[RagChunk]` dan `add_pdf(self, pdf_path: str | Path) -> int`

- [ ] **Step 1: Write the failing tests in `tests/test_rag_engine.py`**

```python
from pathlib import Path
import tempfile
import unittest
import pymupdf
from langchain_core.embeddings import FakeEmbeddings
from src.rag_engine import (
    RagChunk,
    extract_pdf_text,
    HybridRAGRetriever,
)

class BrokenEmbeddings:
    def embed_documents(self, texts):
        raise RuntimeError("Quota exceeded")
    def embed_query(self, text):
        raise RuntimeError("Quota exceeded")

class TestRagEngine(unittest.TestCase):
    def test_faiss_backend_with_fake_embeddings_and_pdf_ingestion(self):
        with tempfile.TemporaryDirectory() as tmp:
            idx_dir = Path(tmp) / "faiss_idx"
            pdf_path = Path(tmp) / "aturan_baru.pdf"
            doc = pymupdf.open()
            page = doc.new_page()
            page.insert_text((72, 72), "Aturan Khusus Ongkir Toko 2026: batas subsidi toko maksimal Rp3.000 per paket.")
            doc.save(str(pdf_path))
            doc.close()

            retriever = HybridRAGRetriever(
                kb_dir=Path("data/knowledge_base"),
                index_dir=idx_dir,
                embedding_model=FakeEmbeddings(size=16),
                prefer_faiss=True,
            )
            self.assertEqual(retriever.active_backend, "faiss")
            added = retriever.add_pdf(pdf_path)
            self.assertGreaterEqual(added, 1)

            res = retriever.retrieve("PMK 37 Tahun 2025 PPh 22 marketplace", top_k=3)
            self.assertEqual(len(res), 3)
            self.assertIsInstance(res[0], RagChunk)
            self.assertEqual(res[0].backend, "faiss")

    def test_review_focus_fallback_when_api_key_missing_or_quota_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            retriever = HybridRAGRetriever(
                kb_dir=Path("data/knowledge_base"),
                index_dir=Path(tmp) / "faiss_idx",
                embedding_model=BrokenEmbeddings(),
                prefer_faiss=True,
            )
            self.assertEqual(retriever.active_backend, "tfidf_fallback")
            self.assertIsNotNone(retriever.fallback_reason)
            res = retriever.retrieve("Berapa tarif PPh 22 marketplace PMK 37 2025?", top_k=3)
            self.assertEqual(len(res), 3)
            self.assertTrue(any("04_pajak" in c.source_file for c in res))

    def test_review_focus_empty_or_corrupt_pdf_raises_descriptive_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_pdf = Path(tmp) / "scan_kosong.pdf"
            doc = pymupdf.open()
            doc.new_page()
            doc.save(str(empty_pdf))
            doc.close()
            with self.assertRaises(ValueError):
                extract_pdf_text(empty_pdf)

            corrupt_pdf = Path(tmp) / "rusak.pdf"
            corrupt_pdf.write_bytes(b"bukan file pdf")
            with self.assertRaises(ValueError):
                extract_pdf_text(corrupt_pdf)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_rag_engine.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.rag_engine'`.

- [ ] **Step 3: Implement `src/rag_engine.py`**

Implementasikan `extract_pdf_text`, `load_markdown_and_pdf_documents`, `split_umkm_documents` (`RecursiveCharacterTextSplitter`), dan `HybridRAGRetriever`. Ketika `prefer_faiss=True` dan embedding tersedia (`embedding_model` injeksi atau `GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=api_key)` saat `api_key` valid), bangun atau muat indeks `FAISS` (`save_local` / `load_local` dengan `allow_dangerous_deserialization=True`) beserta checksum daftar file KB agar indeks otomatis dibuat ulang jika dokumen KB berubah. Apabila `api_key` kosong atau pemanggilan embedding gagal dengan exception apa pun, tangkap secara bersih, simpan alasannya di `fallback_reason`, dan aktifkan retriever TF-IDF lokal berbasis `UMKMRetriever` di `src/knowledge_base.py`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_rag_engine.py tests/test_knowledge_base.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/rag_engine.py tests/test_rag_engine.py
git commit -m "feat: add hybrid FAISS and TF-IDF RAG engine with PyMuPDF PDF ingestion"
```

---

### Task 4: LangChain Agentic Orchestrator & Tools (`src/agent.py`)

**Files:**
- Create: `src/agent.py`
- Test: `tests/test_agent.py`

**Interfaces:**
- Consumes:
  - `src/rag_engine.py` (`HybridRAGRetriever`, `RagChunk`)
  - `src/profit_engine.py` (`MarketplaceProfitInput`, `MarketplaceProfitResult`, `calculate_marketplace_profit`, `format_profit_context`)
  - `langchain.agents.create_agent`, `langchain.tools.tool`, `langchain_google_genai.ChatGoogleGenerativeAI`
  - `ddgs.DDGS`, `requests`, `trafilatura`
- Produces:
  - `ToolTrace` (dataclass: `tool_name: str`, `args: Dict[str, Any]`, `output_preview: str`)
  - `AgentChatResponse` (dataclass: `answer: str`, `mode: str`, `retrieved_chunks: List[RagChunk]`, `tool_traces: List[ToolTrace]`, `citations: List[str]`, `latency_seconds: float`, `error: Optional[str] = None`)
  - `build_umkm_tools(retriever: HybridRAGRetriever, trace_log: List[ToolTrace], retrieved_store: Optional[List[RagChunk]] = None, web_search_fn: Optional[Callable[[str], str]] = None, open_url_fn: Optional[Callable[[str], str]] = None) -> List[Any]`
  - `LabaGuardAgent(retriever: HybridRAGRetriever, api_key: Optional[str] = None, model_name: str = "gemini-3.1-flash-lite", llm: Optional[Any] = None, agent_executor: Optional[Any] = None, web_search_fn: Optional[Callable[[str], str]] = None, open_url_fn: Optional[Callable[[str], str]] = None)`
    - Metode: `ask(self, question: str, chat_history: Optional[List[Dict[str, str]]] = None, mode: Literal["agent_tools", "rag_only", "zero_shot"] = "agent_tools", top_k: int = 3) -> AgentChatResponse`
    - Metode: `analyze_profit(self, result: MarketplaceProfitResult) -> AgentChatResponse`

- [ ] **Step 1: Write the failing tests in `tests/test_agent.py`**

```python
from pathlib import Path
import tempfile
import unittest
from langchain_core.messages import AIMessage
from src.rag_engine import HybridRAGRetriever
from src.profit_engine import MarketplaceProfitInput, calculate_marketplace_profit
from src.agent import LabaGuardAgent, build_umkm_tools, ToolTrace

class StubLLM:
    def invoke(self, messages):
        return AIMessage(content="Simulasi respons LLM berbasis konteks.")

class StubAgentExecutor:
    def invoke(self, payload):
        return {
            "messages": [
                AIMessage(content=[{"type": "text", "text": "Laba bersih Rp15.550 sesuai kalkulator dan PP 20/2026."}])
            ]
        }

class TestLabaGuardAgent(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.retriever = HybridRAGRetriever(
            kb_dir=Path("data/knowledge_base"),
            index_dir=Path(self.tmp.name) / "idx",
            prefer_faiss=False,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_tools_calculate_profit_and_search_regulations(self):
        traces = []
        chunks_buf = []
        tools = {t.name: t for t in build_umkm_tools(self.retriever, traces, chunks_buf)}

        calc_out = tools["calculate_umkm_profit"].invoke({
            "product_name": "Sambal Roa",
            "hpp_per_unit": 18000.0,
            "selling_price": 40000.0,
            "admin_pct": 8.0,
            "promo_pct": 4.5,
            "fixed_fee_per_order": 1250.0,
            "apply_pph22_05_pct": True,
        })
        self.assertIn("15,550", calc_out)
        self.assertEqual(traces[-1].tool_name, "calculate_umkm_profit")

        rag_out = tools["search_umkm_regulations"].invoke({"query": "PMK 37 Tahun 2025 marketplace"})
        self.assertIn("04_pajak_umkm_pp20_2026_pmk37_2025.md", rag_out)
        self.assertGreaterEqual(len(chunks_buf), 1)

    def test_review_focus_web_search_failure_returns_safe_message(self):
        traces = []
        def failing_ddgs(q):
            raise ConnectionError("Network unreachable")
        tools = {t.name: t for t in build_umkm_tools(self.retriever, traces, web_search_fn=failing_ddgs)}
        res = tools["web_search"].invoke({"query": "biaya admin shopee 2026"})
        self.assertIn("SEARCH_FAILED", res)

    def test_agent_modes_and_financial_analysis(self):
        agent = LabaGuardAgent(
            retriever=self.retriever,
            llm=StubLLM(),
            agent_executor=StubAgentExecutor(),
        )
        r_agent = agent.ask("Hitung profit produk", mode="agent_tools")
        self.assertEqual(r_agent.mode, "agent_tools")
        self.assertIn("Laba bersih Rp15.550", r_agent.answer)

        r_rag = agent.ask("Apa aturan PP 20 2026?", mode="rag_only")
        self.assertEqual(r_rag.mode, "rag_only")
        self.assertGreaterEqual(len(r_rag.retrieved_chunks), 1)
        self.assertGreaterEqual(len(r_rag.citations), 1)

        r_zs = agent.ask("Apa aturan PP 20 2026?", mode="zero_shot")
        self.assertEqual(r_zs.mode, "zero_shot")
        self.assertEqual(r_zs.retrieved_chunks, [])

        calc = calculate_marketplace_profit(MarketplaceProfitInput("Kopi", 8000, 18000))
        r_fin = agent.analyze_profit(calc)
        self.assertEqual(r_fin.mode, "financial_analysis")
        self.assertIn("Simulasi respons LLM", r_fin.answer)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_agent.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.agent'`.

- [ ] **Step 3: Implement `src/agent.py`**

Implementasikan `ToolTrace`, `AgentChatResponse`, `build_umkm_tools`, dan `LabaGuardAgent`. Pada `build_umkm_tools`, definisikan 4 tool dengan `@tool`:
1. `search_umkm_regulations(query)`: memanggil `retriever.retrieve(query, top_k=3)`, mencatat trace dan menyimpan chunk ke `retrieved_store`.
2. `calculate_umkm_profit(...)`: memanggil `calculate_marketplace_profit`, menangkap `ValueError` menjadi pesan terstruktur bila input tidak valid, dan mengembalikan `format_profit_context`.
3. `web_search(query)`: memakai `DDGS().text(query, max_results=5)` (atau `web_search_fn`), mengembalikan `"SEARCH_FAILED: ..."` saat gagal.
4. `open_url(url)`: memakai `requests.get` + `trafilatura.extract` (atau `open_url_fn`), mengembalikan pesan error aman saat gagal.

Pada `LabaGuardAgent`, gunakan `ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key, temperature=0.2)` dan `create_agent(model=self.llm, tools=tools, system_prompt=AGENT_SYSTEM_PROMPT)` untuk mode `agent_tools`. Tangani respons yang berbentuk `str` maupun `list` blok konten teks (pola dari `Langchain.ipynb`). Untuk `rag_only`, ambil konteks via `retriever.retrieve` dan panggil `llm.invoke`; untuk `zero_shot`, panggil `llm.invoke` tanpa konteks.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_agent.py tests/test_chatbot.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent.py tests/test_agent.py
git commit -m "feat: add LangChain create_agent orchestrator with RAG, profit calculator, and web tools"
```

---

### Task 5: Evaluasi Komparatif 3-Konfigurasi, Generator Grafik Ilmiah, & Notebook Terpadu

**Files:**
- Modify: `src/evaluator.py`
- Create: `scripts/run_evaluation.py`
- Create: `scripts/generate_poster_charts.py`
- Create: `notebooks/labaguard_end_to_end.ipynb`
- Modify: `tests/test_evaluator.py`

**Interfaces:**
- Consumes: `data/eval_dataset_v2.json`, `src/agent.py` (`AgentChatResponse`), `src/rag_engine.py` (`HybridRAGRetriever`), `src/knowledge_base.py` (`UMKMRetriever`).
- Produces:
  - Penambahan di `src/evaluator.py`:
    - `extract_numeric_candidates(text: str) -> List[float]`
    - `evaluate_numerical_accuracy(answer: str, expected_metrics: Dict[str, float], tolerance_rel: float = 0.01) -> Dict[str, Any]`
    - `check_has_citation(answer: str, expected_source: str, retrieved_sources: Optional[List[str]] = None) -> bool`
    - `evaluate_three_way_comparison(dataset_path: str | Path, zero_shot_fn: Callable[[str], AgentChatResponse], rag_fn: Callable[[str], AgentChatResponse], agent_fn: Callable[[str], AgentChatResponse], tfidf_retriever: Optional[Any] = None, faiss_retriever: Optional[Any] = None, max_samples: Optional[int] = None) -> Dict[str, Any]`
    - `load_evaluation_results(results_path: str | Path = "results/eval_results.json") -> Optional[Dict[str, Any]]`
  - `scripts/run_evaluation.py`: mengeksekusi evaluasi live dan menulis `results/eval_results.json` serta `results/eval_summary.csv`.
  - `scripts/generate_poster_charts.py`: menulis `results/chart_accuracy_comparison.svg`, `results/chart_accuracy_comparison.png`, `results/chart_tradeoff_latency.svg`, `results/chart_tradeoff_latency.png` (300 DPI).

- [ ] **Step 1: Write failing tests in `tests/test_evaluator.py`**

Tambahkan test baru pada `tests/test_evaluator.py` (mempertahankan 3 test lama tetap berjalan):
1. `test_extract_and_evaluate_numerical_accuracy`: menguji teks `"Laba bersih Anda adalah Rp15.550 dan harga jual minimal Rp22.126,44 dengan batas diskon aman 44,68%."` terhadap `expected_metrics={"net_profit": 15550.0, "min_breakeven_price": 22126.44, "max_safe_discount_pct": 44.68}` -> `passed == True`, dan teks salah `Rp99.000` -> `passed == False`.
2. `test_three_way_comparison_structure`: menjalankan `evaluate_three_way_comparison` dengan `max_samples=6` (atau 2 soal per kategori menggunakan mock fungsi `AgentChatResponse`) dan memeriksa kunci `summary_by_mode` (`zero_shot`, `rag_only`, `agent_tools`), `retrieval_comparison`, serta `records`.
3. `test_review_focus_load_evaluation_results_missing_or_corrupt`: memanggil `load_evaluation_results` pada path yang tidak ada dan file JSON korup, memastikan nilai kembaliannya `None` tanpa exception.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_evaluator.py -v`
Expected: FAIL with `ImportError` for new functions in `src.evaluator`.

- [ ] **Step 3: Extend `src/evaluator.py`, write `scripts/run_evaluation.py`, `scripts/generate_poster_charts.py`, and `notebooks/labaguard_end_to_end.ipynb`**

Implementasikan parser angka Rupiah/persentase Indonesia yang menangani pemisah ribuan titik (`Rp15.550` -> `15550.0`) dan koma desimal (`22.126,44` -> `22126.44`, `44,68%` -> `44.68`), evaluasi komparatif 3 konfigurasi, dan `load_evaluation_results`. Di `scripts/run_evaluation.py`, muat `.env`, pastikan `GEMINI_API_KEY` tersedia (keluar dengan kode non-nol dan pesan jelas jika tidak ada), beri jeda antar panggilan API bila diperlukan agar aman dari rate limit, lalu simpan `results/eval_results.json` dan `results/eval_summary.csv`. Di `scripts/generate_poster_charts.py`, terapkan aturan `figure-designer` dan `DESIGN.md` (warna `#64748B`, `#0284C7`, `#0F766E`, `#D97706`, label angka langsung di atas batang, tanpa efek 3D atau grid berlebih, ekspor SVG dan PNG 300 DPI). Buat juga notebook `notebooks/labaguard_end_to_end.ipynb` yang mendokumentasikan alur pengujian dari awal hingga grafik poster.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_evaluator.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/evaluator.py scripts/run_evaluation.py scripts/generate_poster_charts.py notebooks/labaguard_end_to_end.ipynb tests/test_evaluator.py
git commit -m "feat: add 3-way evaluation pipeline, numerical scorer, and poster chart generator"
```

---

### Task 6: Rombak Total Antarmuka Streamlit (`app.py`) sesuai `DESIGN.md`

**Files:**
- Modify: `app.py`
- Modify: `requirements.txt`

**Interfaces:**
- Consumes: `src/rag_engine.py` (`HybridRAGRetriever`), `src/profit_engine.py` (`MarketplaceProfitInput`, `calculate_marketplace_profit`, `CHANNEL_PRESETS`), `src/agent.py` (`LabaGuardAgent`), `src/evaluator.py` (`load_evaluation_results`).
- Produces: Aplikasi web Streamlit responsif dengan 3 tab fungsional penuh (`Asisten Chat Agent`, `Simulator Harga & Anti-Rugi`, `Lab Evaluasi & Bukti Ilmiah`), upload PDF di sidebar, dan `requirements.txt` yang lengkap.

- [ ] **Step 1: Update `requirements.txt`**

Pastikan seluruh paket aktual (`google-genai`, `langchain`, `langchain-core`, `langchain-community`, `langchain-google-genai`, `langchain-groq`, `langchain-text-splitters`, `faiss-cpu`, `PyMuPDF`, `ddgs`, `trafilatura`, `streamlit`, `pandas`, `matplotlib`, `pytest`) tercatat bersih.

- [ ] **Step 2: Implement `app.py` adhering to `DESIGN.md` and `antislop`**

Rombak `app.py` dengan ketentuan:
- Muat `.env` otomatis saat startup (konsisten dengan notebook dosen) dan izinkan input/override `GEMINI_API_KEY` di sidebar.
- Gunakan CSS kustom berdasarkan `DESIGN.md`: canvas `#FBF9F5`, surface `#FFFFFF`, teks `#14221F` / `#475551`, aksen `#0F5132`, font `Plus Jakarta Sans` + `IBM Plex Mono` (`tabular-nums`), fokus keyboard terlihat (`:focus-visible`), tinggi elemen sentuh `>= 44px` pada `@media (max-width: 768px)`, nol *horizontal overflow*, dan nol karakter em-dash (`\u2014`).
- **Sidebar**: pemilih mode demonstrasi (`Agentic RAG + Tools`, `FAISS Vector RAG`, `Zero-Shot LLM`), indikator backend retriever aktif (`FAISS` atau `TF-IDF Fallback` beserta alasan bila fallback), unggah PDF via `st.file_uploader` (disimpan sementara, diekstrak dengan `add_pdf`, dan menangani error PDF kosong/rusak lewat `st.error`), serta tombol reset percakapan.
- **Tab 1 (`Asisten Chat Agent`)**: pengantar singkat, 4 tombol pertanyaan siap uji (*Quick Prompts*), kotak chat dengan empty state informatif, indikator loading saat agent memanggil tool, expander `Jejak Tool & Bukti Perhitungan`, dan expander `Sumber Rujukan Dokumen`.
- **Tab 2 (`Simulator Harga & Anti-Rugi`)**: pemilih *preset* kanal (berlabel jelas sebagai template awal yang dapat diedit), form dengan label terlihat jelas untuk seluruh biaya dan opsi PPh Pasal 22 0,5% (PMK 37/2025), kartu status `PROFIT_AMAN` / `PROFIT_TIPIS` / `RUGI`, metrik `Harga Minimal Anti-Rugi`, `Harga Rekomendasi Target Margin`, `Batas Diskon Aman`, `BEP Bulanan`, grafik *waterfall* rincian potongan menggunakan Matplotlib yang dirender bersih, serta tombol `Analisis Strategi dengan AI`. Tangani `ValueError` dari `profit_engine` dengan pesan error terarah.
- **Tab 3 (`Lab Evaluasi & Bukti Ilmiah`)**: panggil `load_evaluation_results("results/eval_results.json")`. Jika `None`, tampilkan empty state jujur beserta perintah menjalankan `python scripts/run_evaluation.py` dan `python scripts/generate_poster_charts.py`. Jika ada, tampilkan tabel ringkasan dan grafik dari `results/`.

- [ ] **Step 3: Verify `app.py` syntax, AppTest/headless smoke run, and UI accessibility**

Run:
1. `python -m py_compile app.py`
2. Jalankan `streamlit run app.py --server.headless true` di port uji lalu inspeksi langsung menggunakan browser subagent pada ukuran layar desktop (1280px) dan mobile (390px): klik seluruh 3 tab, uji preset simulator, uji kasus error input potongan >= 100%, dan pastikan tidak ada error console maupun *horizontal overflow*.

- [ ] **Step 4: Commit**

```bash
git add app.py requirements.txt
git commit -m "feat: redesign LabaGuard UMKM Streamlit interface with agentic chat, profit simulator, and evaluation lab"
```

---

### Task 7: Eksekusi Evaluasi Live, Poster Ilmiah Siap Cetak, & Dokumentasi Final

**Files:**
- Generate: `results/eval_results.json`, `results/eval_summary.csv`, `results/chart_*.svg`, `results/chart_*.png`
- Create: `poster/poster_ilmiah_labaguard_umkm.html`
- Create/Update: `README.md`

**Interfaces:**
- Consumes: `results/eval_results.json` dan grafik SVG dari `scripts/generate_poster_charts.py` (wajib memakai `GEMINI_API_KEY` valid di `.env`; jika `.env` belum tersedia saat tahap ini, hentikan eksekusi dan minta pengguna menyediakan API key alih-alih membuat angka palsu).
- Produces: Output 2 final berupa `poster/poster_ilmiah_labaguard_umkm.html` siap cetak PDF A1/A2 dan `README.md`.

- [ ] **Step 1: Run live comparative evaluation and generate charts**

Run:
```bash
python scripts/run_evaluation.py
python scripts/generate_poster_charts.py
```
Expected: `results/eval_results.json`, `results/eval_summary.csv`, serta `chart_accuracy_comparison.(svg|png)` dan `chart_tradeoff_latency.(svg|png)` terbentuk dari hasil pengujian live nyata. (Jika `GEMINI_API_KEY` tidak ditemukan, berhenti dan minta `.env` ke pengguna.)

- [ ] **Step 2: Create `poster/poster_ilmiah_labaguard_umkm.html` and `README.md`**

Susun `poster/poster_ilmiah_labaguard_umkm.html` dalam layout multi-kolom A1/A2 dengan CSS `@page` siap cetak PDF (`Ctrl+P -> Save as PDF`), mengikuti palet `DESIGN.md` tanpa karakter em-dash. Wajib memuat 5 bagian sesuai slide foto:
1. Judul, identitas tim/dosen, Latar Belakang masalah margin & regulasi UMKM 2025 hingga 2026, serta Tujuan.
2. Metodologi dan Pendekatan LLM (perbandingan 3 konfigurasi pada 30 skenario `eval_dataset_v2.json`).
3. Arsitektur dan Cara Kerja LabaGuard UMKM (diagram alur SVG bersih dari input hingga 4 `@tool`).
4. Hasil Pengujian dan Evaluasi Respons (tabel metrik eksak dari `results/eval_results.json` + embed grafik `results/chart_accuracy_comparison.svg` dan `results/chart_tradeoff_latency.svg` + temuan kesalahan utama Zero-Shot vs Agentic).
5. Kesimpulan, Keterbatasan, dan Referensi (PP 20/2026, PMK 37/2025, PP 7/2021, UU 33/2014 JPH, Lewis et al. 2020 RAG, Yao et al. 2023 ReAct).

Tulis `README.md` berisi ringkasan proyek, pemetaan komponen praktikum dosen, diagram alur kerja, cara setup `.env`, cara menjalankan aplikasi Streamlit, dan cara menjalankan pengujian (`python -m pytest -v`).

- [ ] **Step 3: Visual inspection of poster and final full verification**

1. Buka `poster/poster_ilmiah_labaguard_umkm.html` di browser untuk memverifikasi tata letak A1/A2, keterbacaan tabel dan grafik, serta tidak ada teks terpotong atau em-dash.
2. Run: `python -m pytest -v`
Expected: Seluruh unit test dari Task 1 hingga Task 5 lulus 100%.

- [ ] **Step 4: Commit**

```bash
git add results/ poster/poster_ilmiah_labaguard_umkm.html README.md
git commit -m "docs: add scientific poster with empirical results and complete project README"
```

---

## Self-Review Checklist

1. **Spec Coverage:**
   - Nama produk, tujuan anti-rugi, dan pemetaan 5 butir Output 1 + 5 butir Output 2: tercakup di Task 1, Task 6, dan Task 7.
   - Penyelarasan notebook dosen (`gemini-3.1-flash-lite`, `FAISS`, `GoogleGenerativeAIEmbeddings`, `PyMuPDF`, `RecursiveCharacterTextSplitter`, `create_agent`, `@tool`, `ddgs`, `trafilatura`, `streamlit`): tercakup di Task 3, Task 4, Task 5, dan Task 6.
   - Regulasi 2025-2026 (PMK 37/2025 & PP 20/2026 & Wajib Halal BPJPH): tercakup di Task 1.
   - Rumus deterministik `profit_engine.py`: tercakup di Task 2.
   - Dataset uji 30 soal dan perbandingan 3 konfigurasi beserta 2 grafik SVG/PNG 300 DPI: tercakup di Task 1 dan Task 5.
   - Antarmuka 3 tab Streamlit sesuai `DESIGN.md` dan Poster Ilmiah 5 bagian siap cetak: tercakup di Task 6 dan Task 7.
2. **Type & Interface Consistency:**
   - Nama kelas dan metode konsisten lintas task (`MarketplaceProfitInput`, `MarketplaceProfitResult`, `calculate_marketplace_profit`, `format_profit_context`, `HybridRAGRetriever`, `RagChunk`, `LabaGuardAgent`, `AgentChatResponse`, `ToolTrace`, `evaluate_three_way_comparison`, `load_evaluation_results`).
3. **Review Focus Coverage:**
   - Kelima failure mode pada bagian Review Focus masing-masing memiliki unit test eksplisit (`test_review_focus_*`) di Task 2, Task 3, Task 4, dan Task 5.
