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

# 1. Konfigurasi Halaman & Metadata
st.set_page_config(
    page_title="SAPA-UMKM: Asisten Regulasi & Keuangan Usaha",
    page_icon="🏪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Injeksi Styling Responsif (Mobile & Desktop)
CUSTOM_CSS = """
<style>
/* Reset dasar dan tipografi sistem */
html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #0f172a;
}

/* Penyesuaian container utama */
.main .block-container {
    max-width: 1080px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    padding-left: 1.25rem;
    padding-right: 1.25rem;
}

/* Header badge */
.badge-tag {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    font-size: 0.8rem;
    font-weight: 600;
    color: #047857;
    background-color: #ecfdf5;
    border: 1px solid #a7f3d0;
    border-radius: 6px;
    margin-bottom: 0.5rem;
}

/* Card ringkasan metrik finansial */
.metric-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03);
}
.metric-card-label {
    font-size: 0.8rem;
    font-weight: 500;
    color: #64748b;
    margin-bottom: 0.25rem;
    text-transform: uppercase;
    letter-spacing: 0.025em;
}
.metric-card-val {
    font-size: 1.35rem;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.2;
}

/* Kotak sitasi dokumen */
.citation-box {
    background-color: #f8fafc;
    border-left: 3px solid #059669;
    border-top: 1px solid #e2e8f0;
    border-right: 1px solid #e2e8f0;
    border-bottom: 1px solid #e2e8f0;
    border-radius: 0 6px 6px 0;
    padding: 0.75rem 1rem;
    margin-top: 0.5rem;
    margin-bottom: 0.75rem;
    font-size: 0.88rem;
}

/* Responsivitas pada layar ponsel (di bawah 768px) */
@media (max-width: 768px) {
    .main .block-container {
        padding-top: 1rem;
        padding-left: 0.75rem;
        padding-right: 0.75rem;
    }
    .metric-card-val {
        font-size: 1.15rem;
    }
    button, input, select {
        min-height: 44px; /* Standar target sentuh mobile */
    }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# 3. Cache Data & Retriever
@st.cache_resource
def get_retriever():
    kb_dir = Path("data/knowledge_base")
    chunks = load_knowledge_base(kb_dir)
    return UMKMRetriever(chunks)


retriever = get_retriever()


# 4. Sidebar Navigasi & Pengaturan
with st.sidebar:
    st.markdown('<span class="badge-tag">Sains Data Semester 7</span>', unsafe_allow_html=True)
    st.title("SAPA-UMKM")
    st.caption("Asisten Regulasi, Legalitas, dan Analisis Keuangan Usaha Mikro Kecil")
    st.divider()

    st.subheader("Konfigurasi Model")
    api_key_input = st.text_input(
        "Google Gemini API Key",
        type="password",
        value=os.getenv("GEMINI_API_KEY", ""),
        help="Kunci API dari Google AI Studio untuk menjalankan model LLM secara langsung.",
    )

    if api_key_input:
        os.environ["GEMINI_API_KEY"] = api_key_input

    model_name = st.selectbox(
        "Pilihan Model",
        options=["gemini-2.5-flash", "gemini-2.5-pro"],
        index=0,
    )

    st.divider()
    st.markdown("### Dokumen Rujukan Resmi")
    st.markdown(
        """
1. PP No. 5/2021 & PP No. 7/2021 (NIB OSS RBA)
2. UU No. 33/2014 & BPJPH (Halal Self-Declare)
3. Peraturan BPOM No. 22/2018 (Izin SPP-IRT)
4. PP No. 55/2022 (PPh Final UMKM 0,5%)
5. Prinsip Akuntansi Biaya HPP & BEP
"""
    )

    if st.button("Hapus Riwayat Chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()


# Inisialisasi Chatbot Instance
chatbot_ready = bool(api_key_input or os.getenv("GEMINI_API_KEY"))
bot = None
if chatbot_ready:
    try:
        bot = UMKMChatbot(
            retriever=retriever,
            api_key=api_key_input or os.getenv("GEMINI_API_KEY"),
            model_name=model_name,
        )
    except Exception as err:
        st.sidebar.error(f"Inisialisasi model terkendala: {err}")


# Inisialisasi Pesan Awal Percakapan
if "messages" not in st.session_state or not st.session_state.messages:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Selamat datang di SAPA-UMKM. Sistem ini disiapkan untuk membantu pelaku usaha "
                "mikro dan kecil menelaah perizinan resmi (NIB OSS, Sertifikasi Halal SEHATI, SPP-IRT), "
                "aturan pajak PP 55/2022, serta simulasi HPP dan titik impas. "
                "Silakan ketik pertanyaan Anda atau pilih topik rujukan cepat di bawah."
            ),
            "sources": [],
            "latency": 0.0,
            "mode": "init",
        }
    ]


# 5. Navigasi Tiga Tab Utama
tab_chat, tab_calc, tab_eval = st.tabs(
    [
        "💬 Konsultasi Regulasi",
        "🧮 Kalkulator HPP & BEP",
        "📊 Evaluasi Empiris & Poster",
    ]
)


# ==============================================================
# TAB 1: KONSULTASI REGULASI (RAG CHAT)
# ==============================================================
with tab_chat:
    st.markdown("### Konsultasi Perizinan dan Kepatuhan Usaha")
    st.caption(
        "Menjawab pertanyaan seputar regulasi usaha menggunakan penelusuran dokumen resmi pemerintah "
        "agar rujukan nomor peraturan dan persyaratannya tetap akurat."
    )

    # Bar Kontrol Mode (Responsif)
    c_mode, c_topk = st.columns([3, 2])
    with c_mode:
        use_rag = st.toggle(
            "Gunakan Dokumen Rujukan (Mode RAG)",
            value=True,
            help="Jika dimatikan, sistem akan menguji model baseline Zero-Shot tanpa konteks rujukan lokal.",
        )
    with c_topk:
        top_k = st.slider("Jumlah Rujukan (top-k)", min_value=1, max_value=5, value=3)

    # Tombol Topik Rujukan Cepat menggunakan st.pills
    QUICK_PROMPTS = {
        "Syarat NIB Mikro": "Apa saja syarat utama membuat NIB bagi pelaku usaha mikro perorangan di OSS?",
        "Halal Gratis (SEHATI)": "Bagaimana alur pendaftaran sertifikasi halal gratis jalur Self-Declare BPJPH?",
        "Batas Bebas Pajak PP 55": "Berapa batas omzet bebas pajak PPh Final 0,5% bagi UMKM orang pribadi menurut PP 55/2022?",
        "SPP-IRT vs BPOM": "Kriteria produk apa yang boleh menggunakan SPP-IRT dan produk apa yang wajib BPOM MD?",
    }

    selected_pill = st.pills(
        "Topik Rujukan Cepat:",
        options=list(QUICK_PROMPTS.keys()),
        selection_mode="single",
        key="quick_pills",
    )

    active_prompt = QUICK_PROMPTS.get(selected_pill) if selected_pill else None

    # Render Percakapan
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"Rujukan Dokumen Terverifikasi ({len(msg['sources'])} bagian)"):
                    for s in msg["sources"]:
                        st.markdown(
                            f"""
<div class="citation-box">
    <strong>{s['source_file']}</strong> &bull; Bagian: <em>{s['section_title']}</em> &bull; Skor Relevansi: <code>{s['score']:.4f}</code><br>
    <div style="margin-top: 0.35rem; color: #334155;">{s['content'][:350]}...</div>
</div>
""",
                            unsafe_allow_html=True,
                        )
            if msg.get("latency") and msg["latency"] > 0:
                st.caption(f"Waktu komputasi: {msg['latency']} detik | Metode: {msg.get('mode', 'rag')}")

    # Input Teks Chat
    chat_input_val = st.chat_input("Tanyakan perizinan, sertifikasi halal, SPP-IRT, atau pajak UMKM...")
    final_query = chat_input_val or active_prompt

    if final_query and (not st.session_state.messages or st.session_state.messages[-1].get("content") != final_query):
        st.session_state.messages.append({"role": "user", "content": final_query})
        with st.chat_message("user"):
            st.markdown(final_query)

        with st.chat_message("assistant"):
            if not chatbot_ready:
                retrieved_chunks = retriever.retrieve(final_query, top_k=top_k)
                info_msg = (
                    "Kunci API Gemini belum dimasukkan pada panel kiri. "
                    "Berikut adalah bagian dokumen rujukan teratas yang ditemukan oleh sistem pencari lokal:"
                )
                st.info(info_msg)
                sources_payload = []
                for c in retrieved_chunks:
                    st.markdown(
                        f"""
<div class="citation-box">
    <strong>{c.source_file}</strong> &bull; Bagian: <em>{c.section_title}</em> &bull; Skor: <code>{c.score:.4f}</code><br>
    <div style="margin-top: 0.35rem; color: #334155;">{c.content}</div>
</div>
""",
                        unsafe_allow_html=True,
                    )
                    sources_payload.append(
                        {
                            "source_file": c.source_file,
                            "section_title": c.section_title,
                            "score": c.score,
                            "content": c.content,
                        }
                    )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": info_msg,
                        "sources": sources_payload,
                        "latency": 0.01,
                        "mode": "offline_retrieval",
                    }
                )
            else:
                with st.spinner("Menelusuri dokumen rujukan dan memproses jawaban..."):
                    history_payload = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages[:-1]
                        if m["role"] in ["user", "assistant"]
                    ]
                    resp = bot.ask(final_query, chat_history=history_payload, use_rag=use_rag, top_k=top_k)
                    st.markdown(resp.answer)

                    sources_payload = [
                        {
                            "source_file": c.source_file,
                            "section_title": c.section_title,
                            "score": c.score,
                            "content": c.content,
                        }
                        for c in resp.retrieved_chunks
                    ]

                    if sources_payload:
                        with st.expander(f"Rujukan Dokumen Terverifikasi ({len(sources_payload)} bagian)"):
                            for s in sources_payload:
                                st.markdown(
                                    f"""
<div class="citation-box">
    <strong>{s['source_file']}</strong> &bull; Bagian: <em>{s['section_title']}</em> &bull; Skor: <code>{s['score']:.4f}</code><br>
    <div style="margin-top: 0.35rem; color: #334155;">{s['content'][:350]}...</div>
</div>
""",
                                    unsafe_allow_html=True,
                                )

                    st.caption(f"Waktu komputasi: {resp.latency_seconds} detik | Metode: {resp.mode}")

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": resp.answer,
                            "sources": sources_payload,
                            "latency": resp.latency_seconds,
                            "mode": resp.mode,
                        }
                    )


# ==============================================================
# TAB 2: KALKULATOR HPP & BEP + REKOMENDASI AI
# ==============================================================
with tab_calc:
    st.markdown("### Kalkulator HPP, Margin, dan Titik Impas (BEP)")
    st.caption(
        "Perhitungan biaya dan titik impas diproses secara deterministik menggunakan logika matematis Python, "
        "kemudian dianalisis oleh model bahasa untuk rekomendasi strategi efisiensi harga dan volume penjualan."
    )

    c_f1, c_f2 = st.columns(2)
    with c_f1:
        st.markdown("#### 1. Biaya Produksi per Batch")
        p_name = st.text_input("Nama Produk", value="Kopi Susu Gula Aren 250ml")
        p_mat = st.number_input("Bahan Baku Langsung per Batch (Rp)", min_value=0.0, value=500000.0, step=25000.0)
        p_lab = st.number_input("Upah Tenaga Kerja Langsung per Batch (Rp)", min_value=0.0, value=200000.0, step=25000.0)
        p_ovh = st.number_input("Overhead Variabel (Kemasan, Stiker, Gas) (Rp)", min_value=0.0, value=100000.0, step=10000.0)
        p_qty = st.number_input("Jumlah Unit Produk per Batch", min_value=1, value=100, step=10)

    with c_f2:
        st.markdown("#### 2. Biaya Tetap & Target Jual")
        p_fix = st.number_input("Biaya Tetap Bulanan (Sewa Tempat, Listrik, Internet) (Rp)", min_value=0.0, value=1200000.0, step=100000.0)
        p_prc = st.number_input("Rencana Harga Jual per Unit (Rp)", min_value=0.0, value=18000.0, step=1000.0)

    try:
        c_in = HPPCalculationInput(
            product_name=p_name,
            raw_material_cost=p_mat,
            direct_labor_cost=p_lab,
            overhead_variable_cost=p_ovh,
            production_units=int(p_qty),
            fixed_monthly_cost=p_fix,
            selling_price_per_unit=p_prc,
        )
        c_out = calculate_hpp_and_bep(c_in)

        st.divider()
        st.markdown("#### 3. Hasil Perhitungan Finansial")

        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        with m_col1:
            st.markdown(
                f"""
<div class="metric-card">
    <div class="metric-card-label">Total Biaya Batch</div>
    <div class="metric-card-val">Rp {c_out.total_production_cost:,.0f}</div>
</div>
""",
                unsafe_allow_html=True,
            )
        with m_col2:
            st.markdown(
                f"""
<div class="metric-card">
    <div class="metric-card-label">HPP per Unit</div>
    <div class="metric-card-val">Rp {c_out.hpp_per_unit:,.0f}</div>
</div>
""",
                unsafe_allow_html=True,
            )
        with m_col3:
            st.markdown(
                f"""
<div class="metric-card">
    <div class="metric-card-label">Laba Bersih per Unit</div>
    <div class="metric-card-val">Rp {c_out.profit_per_unit:,.0f}</div>
</div>
""",
                unsafe_allow_html=True,
            )
        with m_col4:
            st.markdown(
                f"""
<div class="metric-card">
    <div class="metric-card-label">Margin Keuntungan</div>
    <div class="metric-card-val">{c_out.profit_margin_percent:.1f}%</div>
</div>
""",
                unsafe_allow_html=True,
            )

        b_col1, b_col2, b_col3 = st.columns(3)
        bep_u = f"{c_out.bep_units:,.1f} Unit" if c_out.bep_units is not None else "Belum Tercapai"
        bep_r = f"Rp {c_out.bep_rupiah:,.0f}" if c_out.bep_rupiah is not None else "Belum Tercapai"
        status_txt = "Margin Positif" if c_out.is_profitable_per_unit else "Harga Jual di Bawah HPP"

        with b_col1:
            st.markdown(
                f"""
<div class="metric-card">
    <div class="metric-card-label">Target BEP Unit Bulanan</div>
    <div class="metric-card-val">{bep_u}</div>
</div>
""",
                unsafe_allow_html=True,
            )
        with b_col2:
            st.markdown(
                f"""
<div class="metric-card">
    <div class="metric-card-label">Target Omzet BEP Bulanan</div>
    <div class="metric-card-val">{bep_r}</div>
</div>
""",
                unsafe_allow_html=True,
            )
        with b_col3:
            st.markdown(
                f"""
<div class="metric-card">
    <div class="metric-card-label">Status Kelayakan Harga</div>
    <div class="metric-card-val">{status_txt}</div>
</div>
""",
                unsafe_allow_html=True,
            )

        if not c_out.is_profitable_per_unit:
            st.warning("Perhatian: Harga jual saat ini lebih rendah dari HPP per unit. Usaha mengalami defisit pada setiap unit yang terjual.")

        st.divider()
        st.markdown("#### 4. Konsultasi Analisis Strategi Usaha")
        if st.button("Jalankan Analisis Finansial dengan Gemini", width="stretch"):
            if not chatbot_ready:
                st.info("Kunci API Gemini diperlukan untuk menghasilkan telaah interpretatif secara otomatis.")
                st.code(format_calculation_context(c_out), language="text")
            else:
                with st.spinner("Menyusun analisis efisiensi biaya dan kelayakan titik impas..."):
                    f_resp = bot.analyze_financials(c_out)
                    st.markdown("##### Hasil Analisis Konsultan:")
                    st.markdown(f_resp.answer)
                    st.caption(f"Waktu komputasi: {f_resp.latency_seconds} detik")

    except ValueError as e_calc:
        st.error(f"Input tidak valid: {e_calc}")


# ==============================================================
# TAB 3: DASHBOARD EVALUASI EMPIRIS & POSTER ILMIAH
# ==============================================================
with tab_eval:
    st.markdown("### Evaluasi Empiris & Arsitektur Sistem (Bahan Poster Ilmiah)")
    st.caption(
        "Halaman ini menyajikan pengujian empiris kuantitatif pada 20 skenario pertanyaan rujukan "
        "untuk kebutuhan data poster ilmiah."
    )

    e_left, e_right = st.columns([1, 1])

    with e_left:
        st.markdown("#### Uji Retrieval Recall@3 pada Dataset Terstandar")
        eval_data = evaluate_retrieval_dataset(retriever, Path("data/eval_dataset.json"), top_k=3)

        c_t1, c_t2, c_t3 = st.columns(3)
        with c_t1:
            st.markdown(
                f"""
<div class="metric-card">
    <div class="metric-card-label">Total Soal Uji</div>
    <div class="metric-card-val">{eval_data['total_questions']}</div>
</div>
""",
                unsafe_allow_html=True,
            )
        with c_t2:
            st.markdown(
                f"""
<div class="metric-card">
    <div class="metric-card-label">Dokumen Relevan Ditemukan</div>
    <div class="metric-card-val">{eval_data['hits']} / {eval_data['total_questions']}</div>
</div>
""",
                unsafe_allow_html=True,
            )
        with c_t3:
            st.markdown(
                f"""
<div class="metric-card">
    <div class="metric-card-label">Nilai Recall@3</div>
    <div class="metric-card-val">{eval_data['recall_at_k'] * 100:.1f}%</div>
</div>
""",
                unsafe_allow_html=True,
            )

        cat_rows = []
        for c_name, c_stat in eval_data["category_breakdown"].items():
            cat_rows.append(
                {
                    "Kategori Regulasi": c_name,
                    "Total Soal": c_stat["total"],
                    "Hits (@3)": c_stat["hits"],
                    "Recall": f"{c_stat['recall'] * 100:.1f}%",
                }
            )
        st.dataframe(pd.DataFrame(cat_rows), width="stretch", hide_index=True)

    with e_right:
        st.markdown("#### Arsitektur dan Komponen Sistem")
        st.markdown(
            """
| Komponen | Spesifikasi Teknis | Fungsi dalam Proyek |
| :--- | :--- | :--- |
| Model Bahasa | Google Gemini 2.5 Flash | Sintesis jawaban terstruktur dan kontekstual |
| Orkestrasi Prompt | LangChain 1.4.9 (`PromptTemplate`) | Manajemen memori percakapan dan injeksi konteks |
| Mesin Retrieval | TF-IDF + Bigram Cosine Similarity | Pencarian bagian dokumen relevan secara deterministik |
| Modul Finansial | Python Math Engine | Kalkulasi presisi HPP, laba kotor, dan BEP |
| Dataset Uji | 20 Soal Golden QA Terverifikasi | Pengujian empiris Recall@3 dan Fact Coverage |
"""
        )

    st.divider()
    st.markdown("#### Detail Verifikasi 20 Soal Uji Evaluasi")
    df_eval_view = pd.DataFrame(eval_data["details"])
    st.dataframe(
        df_eval_view[["id", "category", "question", "expected_source", "top_score", "hit"]],
        width="stretch",
        hide_index=True,
    )

    with st.expander("Inspeksi Dokumen Knowledge Base Resmi (5 Dokumen)"):
        kb_files = sorted(list(Path("data/knowledge_base").glob("*.md")))
        for kbf in kb_files:
            st.markdown(f"**Nama File:** `{kbf.name}`")
            with st.container():
                st.code(kbf.read_text(encoding="utf-8")[:600] + "\n...", language="markdown")
