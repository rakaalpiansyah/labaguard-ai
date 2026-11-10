# SAPA-UMKM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Membangun aplikasi chatbot SAPA-UMKM berbasis RAG dan Kalkulator Finansial Terstruktur beserta eksperimen evaluasi ilmiah untuk memenuhi Output 1 (AI Chatbot) dan Output 2 (Poster Ilmiah).

**Architecture:** Aplikasi memisahkan basis pengetahuan regulasi UMKM Markdown (`data/knowledge_base/`), mesin pencarian konteks (`src/knowledge_base.py`), kalkulator deterministik HPP dan BEP (`src/calculator.py`), orkestrasi prompt LangChain + Google GenAI (`src/chatbot.py`), serta modul evaluasi ilmiah (`src/evaluator.py`). Antarmuka pengguna disajikan melalui `app.py` (Streamlit) dan eksperimen ilmiah disajikan melalui notebook `notebooks/umkm_chatbot_end_to_end.ipynb`.

**Tech Stack:** Python 3.14, `google-genai==3.0.0`, `langchain==1.4.9` (`langchain-core`), `streamlit==1.67.0`, `pandas`, `numpy`.

**Spec:** `docs/superpowers/specs/2026-11-10-umkm-chatbot-prd.md`

## Global Constraints

- Gunakan versi paket yang sudah terpasang: `google-genai==3.0.0`, `langchain==1.4.9`, `streamlit==1.67.0`.
- Model LLM default adalah `gemini-2.5-flash` melalui `google.genai.Client`.
- Mesin retrieval wajib tetap berfungsi penuh secara offline/lokal menggunakan vektor TF-IDF + Cosine Similarity berbasis `numpy` tanpa bergantung pada kuota API embedding eksternal, serta mengembalikan skor kemiripan terukur.
- Seluruh perhitungan finansial HPP dan BEP wajib dihitung secara deterministik di Python sebelum dikirim ke LLM untuk diinterpretasikan.
- Evaluasi untuk Poster Ilmiah wajib menguji minimal 15-20 skenario pertanyaan UMKM di `data/eval_dataset.json` dengan metrik Recall@3, Fact Coverage Score, dan Latency.

## Review Focus

1. Pertanyaan pengguna kosong atau hanya berisi spasi: `UMKMChatbot.ask()` dan `UMKMRetriever.retrieve()` harus menolak atau mengembalikan respons aman tanpa memanggil API LLM.
2. Harga jual per unit lebih kecil atau sama dengan biaya variabel per unit pada kalkulator BEP: `calculate_hpp_and_bep()` harus menangani kondisi margin kontribusi <= 0 (BEP tidak tercapai / bernilai `None`) tanpa mengalami `ZeroDivisionError`.
3. Jumlah unit produksi bernilai `<= 0` pada kalkulator HPP: fungsi harus melempar `ValueError` dengan pesan yang jelas.
4. Ketiadaan `GEMINI_API_KEY` saat pengujian unit atau demo awal: `UMKMChatbot` harus menyediakan pesan error terstruktur atau mendukung injeksi mock client agar pengujian unit tidak gagal karena kredensial.
5. Pertanyaan di luar konteks UMKM: prompt sistem harus mengarahkan model untuk menolak secara sopan dan mengembalikan fokus ke domain UMKM dan bisnis.

---

### Task 1: Kurasi Basis Pengetahuan UMKM & Dataset Evaluasi Ilmiah

**Files:**
- Create: `data/knowledge_base/01_panduan_nib_oss.md`
- Create: `data/knowledge_base/02_sertifikasi_halal_bpjph.md`
- Create: `data/knowledge_base/03_izin_edar_spp_irt.md`
- Create: `data/knowledge_base/04_pajak_dan_keuangan_umkm.md`
- Create: `data/knowledge_base/05_strategi_hpp_dan_pemasaran.md`
- Create: `data/eval_dataset.json`
- Create: `src/__init__.py`
- Create: `src/knowledge_base.py`
- Create: `tests/test_knowledge_base.py`

**Interfaces:**
- Produces:
  - `DocumentChunk(chunk_id: str, source_file: str, section_title: str, content: str, score: float = 0.0)` in `src/knowledge_base.py`
  - `load_knowledge_base(kb_dir: str | Path) -> list[DocumentChunk]` in `src/knowledge_base.py`
  - `UMKMRetriever(chunks: list[DocumentChunk])` with method `retrieve(query: str, top_k: int = 3) -> list[DocumentChunk]` in `src/knowledge_base.py`

- [ ] **Step 1: Write the failing test in `tests/test_knowledge_base.py`**

```python
from pathlib import Path
from src.knowledge_base import load_knowledge_base, UMKMRetriever

def test_load_and_retrieve_knowledge_base():
    kb_dir = Path("data/knowledge_base")
    chunks = load_knowledge_base(kb_dir)
    assert len(chunks) >= 15
    retriever = UMKMRetriever(chunks)
    results = retriever.retrieve("Berapa batas omzet bebas pajak PPh final UMKM orang pribadi?", top_k=3)
    assert len(results) == 3
    assert any("500" in r.content or "pajak" in r.source_file for r in results)
    assert results[0].score >= results[1].score

def test_retrieve_empty_query():
    kb_dir = Path("data/knowledge_base")
    retriever = UMKMRetriever(load_knowledge_base(kb_dir))
    assert retriever.retrieve("   ", top_k=3) == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest discover -s tests -p "test_knowledge_base.py" -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src'`

- [ ] **Step 3: Create the 5 UMKM Markdown documents in `data/knowledge_base/`, `data/eval_dataset.json` (20 QA items with keys `id`, `category`, `question`, `expected_source`, `required_keywords`, `reference_answer`), and implement `src/knowledge_base.py`**

Implement `load_knowledge_base(kb_dir: str | Path) -> list[DocumentChunk]` by splitting each `.md` file on `## ` headings, and implement `UMKMRetriever` using tokenized TF-IDF + bigrams with `numpy` cosine similarity.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m unittest discover -s tests -p "test_knowledge_base.py" -v`
Expected: PASS

---

### Task 2: Modul Kalkulator Deterministik HPP & BEP

**Files:**
- Create: `src/calculator.py`
- Create: `tests/test_calculator.py`

**Interfaces:**
- Produces:
  - `HPPCalculationInput(product_name: str, raw_material_cost: float, direct_labor_cost: float, overhead_variable_cost: float, production_units: int, fixed_monthly_cost: float, selling_price_per_unit: float)`
  - `HPPCalculationResult(product_name: str, total_production_cost: float, hpp_per_unit: float, selling_price_per_unit: float, profit_per_unit: float, profit_margin_percent: float, bep_units: float | None, bep_rupiah: float | None, is_profitable_per_unit: bool)`
  - `calculate_hpp_and_bep(data: HPPCalculationInput) -> HPPCalculationResult`
  - `format_calculation_context(result: HPPCalculationResult) -> str`

- [ ] **Step 1: Write the failing test in `tests/test_calculator.py`**

```python
import pytest
from src.calculator import HPPCalculationInput, calculate_hpp_and_bep

def test_calculate_hpp_and_bep_standard():
    inp = HPPCalculationInput(
        product_name="Kopi Susu Gula Aren",
        raw_material_cost=500_000,
        direct_labor_cost=200_000,
        overhead_variable_cost=100_000,
        production_units=100,
        fixed_monthly_cost=1_200_000,
        selling_price_per_unit=18_000,
    )
    res = calculate_hpp_and_bep(inp)
    assert res.total_production_cost == 800_000
    assert res.hpp_per_unit == 8_000
    assert res.profit_per_unit == 10_000
    assert res.bep_units == 120.0
    assert res.bep_rupiah == 2_160_000.0
    assert res.is_profitable_per_unit is True

def test_calculate_bep_when_selling_price_below_hpp():
    inp = HPPCalculationInput(
        product_name="Keripik Singkong",
        raw_material_cost=500_000,
        direct_labor_cost=100_000,
        overhead_variable_cost=0,
        production_units=100,
        fixed_monthly_cost=500_000,
        selling_price_per_unit=5_000,
    )
    res = calculate_hpp_and_bep(inp)
    assert res.hpp_per_unit == 6_000
    assert res.is_profitable_per_unit is False
    assert res.bep_units is None
    assert res.bep_rupiah is None

def test_calculate_invalid_units():
    inp = HPPCalculationInput("Produk", 100_000, 0, 0, 0, 100_000, 10_000)
    try:
        calculate_hpp_and_bep(inp)
        assert False, "Expected ValueError"
    except ValueError:
        pass
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest discover -s tests -p "test_calculator.py" -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.calculator'`

- [ ] **Step 3: Implement `src/calculator.py`**

Compute `total_production_cost = raw_material_cost + direct_labor_cost + overhead_variable_cost`, `hpp_per_unit = total_production_cost / production_units`, `profit_per_unit = selling_price_per_unit - hpp_per_unit`. If `profit_per_unit > 0`, compute `bep_units = fixed_monthly_cost / profit_per_unit` and `bep_rupiah = bep_units * selling_price_per_unit`; otherwise set both to `None`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m unittest discover -s tests -p "test_calculator.py" -v`
Expected: PASS

---

### Task 3: Orkestrasi Prompt LangChain & Google GenAI Chatbot (`src/chatbot.py`)

**Files:**
- Create: `src/chatbot.py`
- Create: `tests/test_chatbot.py`

**Interfaces:**
- Consumes:
  - `UMKMRetriever`, `DocumentChunk` from `src/knowledge_base.py`
  - `HPPCalculationResult`, `format_calculation_context` from `src/calculator.py`
- Produces:
  - `ChatResponse(answer: str, retrieved_chunks: list[DocumentChunk], prompt_used: str, latency_seconds: float, mode: str)`
  - `UMKMChatbot(retriever: UMKMRetriever, api_key: str | None = None, model_name: str = "gemini-2.5-flash", client: Any = None)`
    - `ask(question: str, chat_history: list[dict[str, str]] | None = None, use_rag: bool = True, top_k: int = 3) -> ChatResponse`
    - `analyze_financials(calc_result: HPPCalculationResult) -> ChatResponse`

- [ ] **Step 1: Write the failing test in `tests/test_chatbot.py`**

```python
from pathlib import Path
from src.knowledge_base import load_knowledge_base, UMKMRetriever
from src.calculator import HPPCalculationInput, calculate_hpp_and_bep
from src.chatbot import UMKMChatbot

class DummyModels:
    def generate_content(self, model, contents, config=None):
        class Resp:
            text = f"Jawaban simulasi untuk model {model}"
        return Resp()

class DummyClient:
    def __init__(self):
        self.models = DummyModels()

def test_chatbot_rag_and_zeroshot_modes():
    retriever = UMKMRetriever(load_knowledge_base(Path("data/knowledge_base")))
    bot = UMKMChatbot(retriever=retriever, client=DummyClient())
    rag_resp = bot.ask("Apa syarat membuat NIB di OSS?", use_rag=True)
    assert rag_resp.mode == "rag"
    assert len(rag_resp.retrieved_chunks) == 3
    assert "KONTEKS DOKUMEN RESMI" in rag_resp.prompt_used

    zs_resp = bot.ask("Apa syarat membuat NIB di OSS?", use_rag=False)
    assert zs_resp.mode == "zero_shot"
    assert len(zs_resp.retrieved_chunks) == 0

def test_chatbot_empty_question():
    retriever = UMKMRetriever(load_knowledge_base(Path("data/knowledge_base")))
    bot = UMKMChatbot(retriever=retriever, client=DummyClient())
    resp = bot.ask("   ")
    assert "Silakan masukkan pertanyaan" in resp.answer
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest discover -s tests -p "test_chatbot.py" -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.chatbot'`

- [ ] **Step 3: Implement `src/chatbot.py` using `langchain_core.prompts.PromptTemplate` and `google.genai.Client`**

Construct structured `PromptTemplate` instances for RAG consultation, Zero-Shot baseline, and Financial Analysis. Use `google.genai.Client(api_key=...)` when no custom client is injected.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m unittest discover -s tests -p "test_chatbot.py" -v`
Expected: PASS

---

### Task 4: Modul Evaluasi Eksperimen Ilmiah untuk Poster (`src/evaluator.py`)

**Files:**
- Create: `src/evaluator.py`
- Create: `tests/test_evaluator.py`

**Interfaces:**
- Consumes:
  - `UMKMRetriever` from `src/knowledge_base.py`
  - `UMKMChatbot` from `src/chatbot.py`
- Produces:
  - `compute_keyword_coverage(answer: str, required_keywords: list[str]) -> float`
  - `evaluate_retrieval_dataset(retriever: UMKMRetriever, dataset_path: str | Path, top_k: int = 3) -> dict[str, Any]`
  - `run_comparative_evaluation(bot: UMKMChatbot, dataset_path: str | Path, max_samples: int | None = None) -> dict[str, Any]`

- [ ] **Step 1: Write the failing test in `tests/test_evaluator.py`**

```python
from pathlib import Path
from src.knowledge_base import load_knowledge_base, UMKMRetriever
from src.evaluator import compute_keyword_coverage, evaluate_retrieval_dataset

def test_keyword_coverage_and_retrieval_eval():
    score = compute_keyword_coverage("Batas omzet bebas pajak adalah Rp500 juta sesuai PP 55", ["500 juta", "PP 55", "NIB"])
    assert round(score, 2) == 0.67

    retriever = UMKMRetriever(load_knowledge_base(Path("data/knowledge_base")))
    report = evaluate_retrieval_dataset(retriever, Path("data/eval_dataset.json"), top_k=3)
    assert report["total_questions"] == 20
    assert report["recall_at_k"] >= 0.85
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest discover -s tests -p "test_evaluator.py" -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.evaluator'`

- [ ] **Step 3: Implement `src/evaluator.py`**

Implement `compute_keyword_coverage`, `evaluate_retrieval_dataset`, and `run_comparative_evaluation` so that both offline retrieval metrics and end-to-end LLM comparison metrics (RAG vs Zero-Shot) are generated cleanly as dictionaries/DataFrames ready for visualization.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m unittest discover -s tests -p "test_evaluator.py" -v`
Expected: PASS

---

### Task 5: Aplikasi Web Interaktif Streamlit (`app.py`) & Notebook End-to-End (`notebooks/umkm_chatbot_end_to_end.ipynb`)

**Files:**
- Create: `app.py`
- Create: `notebooks/umkm_chatbot_end_to_end.ipynb`

**Interfaces:**
- Consumes:
  - `load_knowledge_base`, `UMKMRetriever` from `src/knowledge_base.py`
  - `HPPCalculationInput`, `calculate_hpp_and_bep` from `src/calculator.py`
  - `UMKMChatbot` from `src/chatbot.py`
  - `evaluate_retrieval_dataset`, `run_comparative_evaluation` from `src/evaluator.py`

- [ ] **Step 1: Implement `app.py` with 3 structured tabs**
  - Tab 1: Konsultasi UMKM (Chat interaktif, pilihan tombol pertanyaan contoh, toggle perbandingan mode RAG vs Zero-Shot, dan expander sitasi sumber dokumen beserta skor kemiripan).
  - Tab 2: Kalkulator HPP & BEP + Analisis Strategi AI.
  - Tab 3: Dashboard Evaluasi & Metodologi (menampilkan metrik Recall@3 pada 20 soal uji, eksplorasi dokumen Knowledge Base, dan ringkasan arsitektur untuk demonstrasi ke dosen).

- [ ] **Step 2: Create `notebooks/umkm_chatbot_end_to_end.ipynb`**
  - Memuat tahapan terstruktur: (1) Setup & Verifikasi Paket, (2) Eksplorasi Knowledge Base UMKM, (3) Uji Coba Retriever & Skor Kemiripan, (4) Simulasi Kalkulator HPP & BEP, (5) Uji Interaksi Chatbot RAG vs Zero-Shot, (6) Eksperimen Evaluasi Kuantitatif untuk Poster Ilmiah.

- [ ] **Step 3: Verify application and notebook imports**

Run: `python -m unittest discover -s tests -v && python -c "import app; print('Streamlit app module loaded cleanly')"`
Expected: All unit tests PASS and `app.py` imports without errors.
