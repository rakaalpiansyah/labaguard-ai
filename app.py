import os
from pathlib import Path
import streamlit as st
import pandas as pd

from src.knowledge_base import load_knowledge_base, UMKMRetriever
from src.calculator import (
    HPPCalculationInput,
    calculate_hpp_and_bep,
    format_calculation_context,
)
from src.chatbot import UMKMChatbot
from src.evaluator import evaluate_retrieval_dataset

# 1. Konfigurasi Halaman
st.set_page_config(
    page_title="SAPA-UMKM: Asisten Cerdas Regulasi & Keuangan",
    page_icon="🏪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Inisialisasi Resource / Cache
@st.cache_resource
def get_retriever():
    kb_dir = Path("data/knowledge_base")
    chunks = load_knowledge_base(kb_dir)
    return UMKMRetriever(chunks)

retriever = get_retriever()

# 3. Sidebar
st.sidebar.title("🏪 SAPA-UMKM")
st.sidebar.caption("Sistem Asisten Perizinan & Analitik Usaha Mikro Kecil Menengah")
st.sidebar.markdown("---")

api_key_input = st.sidebar.text_input(
    "Google Gemini API Key",
    type="password",
    value=os.getenv("GEMINI_API_KEY", ""),
    help="Masukkan API key Google AI Studio Anda untuk menjalankan inferensi LLM langsung.",
)

if api_key_input:
    os.environ["GEMINI_API_KEY"] = api_key_input

model_name = st.sidebar.selectbox(
    "Model LLM",
    options=["gemini-2.5-flash", "gemini-2.5-pro"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
**Informasi Proyek:**
- Domain: UMKM dan Bisnis
- Semester: 7 Sains Data
- Output 1: AI Chatbot Interaktif
- Output 2: Poster Ilmiah & Evaluasi Empiris
- Integrasi: LangChain 1.4.9, Google GenAI 3.0.0, Streamlit 1.67.0
"""
)

# Inisialisasi Chatbot
chatbot_ready = bool(api_key_input or os.getenv("GEMINI_API_KEY"))
bot = None
if chatbot_ready:
    try:
        bot = UMKMChatbot(
            retriever=retriever,
            api_key=api_key_input or os.getenv("GEMINI_API_KEY"),
            model_name=model_name,
        )
    except Exception as e:
        st.sidebar.error(f"Gagal inisialisasi Gemini: {e}")

# 4. Inisialisasi Session State Percakapan
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Halo! Saya **SAPA-UMKM**, asisten berbasis AI dan dokumen resmi perizinan usaha. "
                "Saya dapat membantu Anda memahami prosedur NIB OSS, Sertifikasi Halal Gratis (SEHATI), "
                "izin edar SPP-IRT, ketentuan PPh Final UMKM PP 55/2022, hingga kalkulasi HPP dan BEP. "
                "Ada yang ingin Anda konsultasikan?"
            ),
            "sources": [],
            "latency": 0.0,
            "mode": "init",
        }
    ]

# 5. Navigasi Tab Utama
tab_chat, tab_calc, tab_eval = st.tabs(
    ["💬 Konsultasi Regulasi (RAG Chat)", "🧮 Kalkulator HPP & BEP + AI", "📊 Dashboard Evaluasi & Poster"]
)

# ==========================================
# TAB 1: KONSULTASI REGULASI (RAG CHAT)
# ==========================================
with tab_chat:
    st.subheader("Konsultasi Regulasi & Perizinan UMKM Berbasis Dokumen Resmi")
    st.write(
        "Chatbot ini menggunakan pendekatan Retrieval-Augmented Generation (RAG) untuk menjawab "
        "pertanyaan seputar legalitas, perizinan, dan perpajakan UMKM berdasarkan dokumen rujukan resmi pemerintah."
    )

    col_mode, col_topk = st.columns([3, 1])
    with col_mode:
        use_rag = st.toggle("Gunakan Dokumen Rujukan Resmi (Mode RAG)", value=True, help="Matikan untuk menguji respons baseline Zero-Shot tanpa RAG.")
    with col_topk:
        top_k = st.slider("Top Konteks (k)", min_value=1, max_value=5, value=3)

    st.markdown("**Contoh Pertanyaan Cepat untuk Demo:**")
    quick_cols = st.columns(4)
    quick_queries = [
        "Apa saja syarat membuat NIB usaha mikro perorangan?",
        "Bagaimana cara daftar Sertifikasi Halal gratis SEHATI?",
        "Berapa batas omzet bebas pajak PPh Final UMKM?",
        "Kriteria produk apa yang boleh izin SPP-IRT vs BPOM MD?",
    ]
    selected_quick_query = None
    for i, col in enumerate(quick_cols):
        if col.button(quick_queries[i], key=f"quick_{i}", width="stretch"):
            selected_quick_query = quick_queries[i]

    # Render Riwayat Chat
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"📚 Rujukan Dokumen Resmi Terverifikasi ({len(msg['sources'])} bagian)"):
                    for s in msg["sources"]:
                        st.markdown(f"**Dokumen:** `{s['source_file']}` | **Topik:** {s['section_title']} | **Skor Relevansi:** `{s['score']:.4f}`")
                        st.caption(s["content"][:300] + ("..." if len(s["content"]) > 300 else ""))
            if msg.get("latency"):
                st.caption(f"⏱️ Waktu respons: {msg['latency']} detik | Mode: {msg.get('mode', 'rag')}")

    # Input Chat
    prompt = st.chat_input("Tanyakan seputar NIB, Sertifikasi Halal, SPP-IRT, atau Pajak UMKM...") or selected_quick_query
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if not chatbot_ready:
                answer = (
                    "⚠️ **API Key Belum Terdeteksi:** Masukkan Google Gemini API Key Anda pada sidebar kiri "
                    "untuk mengaktifkan generasi jawaban langsung. Sebagai alternatif demonstrasi offline, "
                    "berikut adalah potongan dokumen rujukan teratas yang relevan dari Knowledge Base:"
                )
                retrieved = retriever.retrieve(prompt, top_k=top_k)
                st.warning(answer)
                sources_data = []
                for c in retrieved:
                    st.markdown(f"- **{c.source_file}** ({c.section_title}) — Skor: `{c.score}`")
                    st.caption(c.content)
                    sources_data.append({"source_file": c.source_file, "section_title": c.section_title, "score": c.score, "content": c.content})
                
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources_data,
                    "latency": 0.01,
                    "mode": "offline_retrieval_only",
                })
            else:
                with st.spinner("Mencari dokumen rujukan dan menghasilkan jawaban..."):
                    history_payload = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages[:-1]
                        if m["role"] in ["user", "assistant"]
                    ]
                    resp = bot.ask(prompt, chat_history=history_payload, use_rag=use_rag, top_k=top_k)
                    st.markdown(resp.answer)

                    sources_data = [
                        {
                            "source_file": c.source_file,
                            "section_title": c.section_title,
                            "score": c.score,
                            "content": c.content,
                        }
                        for c in resp.retrieved_chunks
                    ]

                    if sources_data:
                        with st.expander(f"📚 Rujukan Dokumen Resmi Terverifikasi ({len(sources_data)} bagian)"):
                            for s in sources_data:
                                st.markdown(f"**Dokumen:** `{s['source_file']}` | **Topik:** {s['section_title']} | **Skor Relevansi:** `{s['score']:.4f}`")
                                st.caption(s["content"][:300] + ("..." if len(s["content"]) > 300 else ""))

                    st.caption(f"⏱️ Waktu respons: {resp.latency_seconds} detik | Mode: {resp.mode}")

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": resp.answer,
                        "sources": sources_data,
                        "latency": resp.latency_seconds,
                        "mode": resp.mode,
                    })

# ==========================================
# TAB 2: KALKULATOR HPP & BEP + AI
# ==========================================
with tab_calc:
    st.subheader("Kalkulator Finansial Deterministik HPP & BEP")
    st.write(
        "Kombinasi perhitungan presisi matematis Python dengan analisis interpretatif LLM Gemini. "
        "Menghilangkan risiko kesalahan hitung aritmatika yang sering terjadi jika LLM menghitung langsung secara mentah."
    )

    col_in1, col_in2 = st.columns(2)
    with col_in1:
        st.markdown("##### 1. Data Produksi & Biaya Variabel")
        prod_name = st.text_input("Nama Produk", value="Kopi Susu Gula Aren 250ml")
        raw_mat = st.number_input("Biaya Bahan Baku Langsung per Batch (Rp)", min_value=0.0, value=500000.0, step=25000.0)
        labor = st.number_input("Biaya Tenaga Kerja Langsung per Batch (Rp)", min_value=0.0, value=200000.0, step=25000.0)
        overhead = st.number_input("Biaya Overhead Variabel per Batch (Botol, Stiker, Gas) (Rp)", min_value=0.0, value=100000.0, step=10000.0)
        units = st.number_input("Jumlah Unit yang Dihasilkan per Batch (Unit)", min_value=1, value=100, step=5)

    with col_in2:
        st.markdown("##### 2. Biaya Tetap & Target Harga Jual")
        fixed_cost = st.number_input("Total Biaya Tetap Bulanan (Sewa Tempat, Listrik, Internet) (Rp)", min_value=0.0, value=1200000.0, step=100000.0)
        selling_price = st.number_input("Rencana Harga Jual per Unit (Rp)", min_value=0.0, value=18000.0, step=1000.0)

    try:
        calc_input = HPPCalculationInput(
            product_name=prod_name,
            raw_material_cost=raw_mat,
            direct_labor_cost=labor,
            overhead_variable_cost=overhead,
            production_units=int(units),
            fixed_monthly_cost=fixed_cost,
            selling_price_per_unit=selling_price,
        )
        calc_result = calculate_hpp_and_bep(calc_input)

        st.markdown("---")
        st.markdown("##### 3. Hasil Kalkulasi Finansial")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Biaya Batch", f"Rp {calc_result.total_production_cost:,.0f}")
        m2.metric("HPP per Unit", f"Rp {calc_result.hpp_per_unit:,.0f}")
        m3.metric("Laba Bersih per Unit", f"Rp {calc_result.profit_per_unit:,.0f}")
        m4.metric("Margin Keuntungan", f"{calc_result.profit_margin_percent:.1f}%")

        b1, b2, b3 = st.columns(3)
        bep_u_str = f"{calc_result.bep_units:,.1f} Unit" if calc_result.bep_units is not None else "Tidak Tercapai"
        bep_rp_str = f"Rp {calc_result.bep_rupiah:,.0f}" if calc_result.bep_rupiah is not None else "Tidak Tercapai"
        status_label = "MENGUNTUNGKAN" if calc_result.is_profitable_per_unit else "POTENSI RUGI"

        b1.metric("Target BEP Unit Bulanan", bep_u_str)
        b2.metric("Target BEP Omzet Bulanan", bep_rp_str)
        b3.metric("Status Kelayakan Unit", status_label)

        if not calc_result.is_profitable_per_unit:
            st.error("⚠️ Peringatan: Harga jual berada di bawah HPP per unit! Usaha akan merugi di setiap unit yang terjual.")

        st.markdown("---")
        st.markdown("##### 4. Rekomendasi & Analisis Strategi AI")
        if st.button("🚀 Analisis Strategi Finansial dengan Gemini AI", width="stretch"):
            if not chatbot_ready:
                st.warning("Silakan masukkan Google Gemini API Key di sidebar untuk mengaktifkan analisis strategi bisnis otomatis.")
                st.text_area("Format Konteks Finansial yang Disiapkan untuk LLM:", format_calculation_context(calc_result), height=180)
            else:
                with st.spinner("Menganalisis margin dan target BEP produk..."):
                    fin_resp = bot.analyze_financials(calc_result)
                    st.success("Analisis Finansial Selesai!")
                    st.markdown(fin_resp.answer)
                    st.caption(f"⏱️ Waktu analisis: {fin_resp.latency_seconds} detik")

    except ValueError as val_err:
        st.error(f"Kesalahan input kalkulator: {val_err}")

# ==========================================
# TAB 3: DASHBOARD EVALUASI & POSTER ILMIAH
# ==========================================
with tab_eval:
    st.subheader("Dashboard Evaluasi Empiris & Arsitektur (Bahan Poster Ilmiah)")
    st.write(
        "Sesuai instruksi Big Project, poster ilmiah wajib memuat metodologi, arsitektur, dan hasil pengujian terukur, "
        "bukan sekadar promosi fitur. Halaman ini menyediakan metrik evaluasi kuantitatif dari dataset uji ilmiah."
    )

    eval_col1, eval_col2 = st.columns([1, 1])

    with eval_col1:
        st.markdown("##### 1. Pengujian Retrieval Recall@3 pada Golden QA Dataset")
        eval_report = evaluate_retrieval_dataset(retriever, Path("data/eval_dataset.json"), top_k=3)

        em1, em2, em3 = st.columns(3)
        em1.metric("Total Pertanyaan Uji", eval_report["total_questions"])
        em2.metric("Retrieval Hits", f"{eval_report['hits']} / {eval_report['total_questions']}")
        em3.metric("Recall@3", f"{eval_report['recall_at_k'] * 100:.1f}%")

        # Tabel Breakdown Kategori
        cat_rows = []
        for cat, stats in eval_report["category_breakdown"].items():
            cat_rows.append({
                "Kategori Topik": cat,
                "Jumlah Soal": stats["total"],
                "Hits @3": stats["hits"],
                "Recall (%)": f"{stats['recall'] * 100:.1f}%",
            })
        st.dataframe(pd.DataFrame(cat_rows), width="stretch")

    with eval_col2:
        st.markdown("##### 2. Spesifikasi Metodologi Sistem")
        st.markdown(
            """
| Komponen | Spesifikasi & Algoritma | Peran dalam Sistem |
| :--- | :--- | :--- |
| **Model Generasi** | Google Gemini 2.5 Flash | Sintesis jawaban santun dan kontekstual |
| **Orkestrator** | LangChain 1.4.9 (`PromptTemplate`) | Injeksi konteks dinamis & riwayat chat |
| **Retrieval Engine** | TF-IDF + Bigrams Cosine Sim | Pencarian dokumen berkecepatan tinggi tanpa hambatan kuota |
| **Kalkulator** | Deterministic Math Engine (Python) | Perhitungan presisi HPP & BEP tanpa halusinasi aritmatika |
| **Basis Dokumen** | 5 Panduan Regulasi Resmi | NIB OSS, Halal SEHATI, SPP-IRT, Pajak PP 55, HPP/BEP |
"""
        )

    st.markdown("---")
    st.markdown("##### 3. Detail Soal Uji dan Verifikasi Retrieval")
    df_details = pd.DataFrame(eval_report["details"])
    st.dataframe(
        df_details[["id", "category", "question", "expected_source", "top_score", "hit"]],
        width="stretch",
    )
