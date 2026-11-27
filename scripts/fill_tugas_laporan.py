"""Fill tugasLaporan.docx for LabaGuard UMKM while strictly preserving the original FST UIN SGD template."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET
import zipfile

from docx import Document
from docx.shared import Pt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCX_PATH = PROJECT_ROOT / "tugasLaporan.docx"


def _copy_run_rpr(source_run: Any, target_run: Any) -> None:
    """Copy explicit font attributes from a template run without copying bold/italic emphasis."""
    if source_run is None:
        target_run.font.name = "Times New Roman"
        return
    if source_run.font.name:
        target_run.font.name = source_run.font.name
    else:
        target_run.font.name = "Times New Roman"
    if source_run.font.size is not None:
        target_run.font.size = source_run.font.size
    if source_run.font.color is not None and source_run.font.color.rgb is not None:
        target_run.font.color.rgb = source_run.font.color.rgb
    target_run.bold = False
    target_run.italic = False


def _set_paragraph_text_preserving_format(
    paragraph: Any,
    text: str,
    template_run: Optional[Any] = None,
    fallback_size_pt: Optional[float] = None,
) -> None:
    """Replace paragraph text cleanly while cloning template run font formatting."""
    if template_run is None and paragraph.runs:
        template_run = paragraph.runs[0]
    p_elem = paragraph._p
    for child in list(p_elem):
        if child.tag.endswith("}r"):
            p_elem.remove(child)
    run = paragraph.add_run(text)
    _copy_run_rpr(template_run, run)
    if run.font.size is None and fallback_size_pt is not None:
        run.font.size = Pt(fallback_size_pt)


def _set_cell_text_preserving_format(cell: Any, text: str, sibling_cell: Optional[Any] = None) -> None:
    """Fill a table cell while preserving its original paragraph and run font formatting."""
    template_run = None
    if cell.paragraphs and cell.paragraphs[0].runs:
        template_run = cell.paragraphs[0].runs[0]
    elif sibling_cell is not None and sibling_cell.paragraphs and sibling_cell.paragraphs[0].runs:
        template_run = sibling_cell.paragraphs[0].runs[0]

    # Remove extra paragraphs in the cell if any, then update paragraph[0]
    for extra_p in cell.paragraphs[1:]:
        extra_p._element.getparent().remove(extra_p._element)
    _set_paragraph_text_preserving_format(cell.paragraphs[0], text, template_run=template_run)


def _is_dotted_placeholder(text: str) -> bool:
    stripped = text.strip()
    return len(stripped) >= 10 and set(stripped) <= {"."}


def _remove_paragraph(paragraph: Any) -> None:
    parent = paragraph._element.getparent()
    if parent is not None:
        parent.remove(paragraph._element)


# Question prefix -> answer for dotted-line blocks inside outer cell
DOTTED_ANSWERS: Dict[str, str] = {
    # Bagian 1.B Analisis Alur Kerja Chatbot (starter template Multazam)
    "1. Apa tujuan utama aplikasi chatbot Multazam?": (
        "Tujuan utama aplikasi chatbot Multazam pada starter template adalah menyediakan "
        "layanan informasi dan konsultasi ibadah haji serta umrah berbasis antarmuka web "
        "Streamlit dan model Gemini agar calon jemaah memperoleh jawaban yang terstruktur, "
        "cepat, dan konsisten."
    ),
    "2. Siapa target pengguna aplikasi tersebut?": (
        "Target pengguna aplikasi Multazam adalah calon jemaah haji dan umrah, jemaah yang "
        "sedang mempersiapkan manasik, serta anggota keluarga atau pendamping jemaah (termasuk "
        "jemaah lanjut usia) yang membutuhkan panduan praktis."
    ),
    "3. Bagaimana proses pesan dari pengguna diteruskan ke model Gemini hingga menghasilkan jawaban?": (
        "Pengguna mengetik pesan melalui st.chat_input(), lalu teks disimpan ke "
        "st.session_state dalam bentuk HumanMessage bersama SystemMessage dan riwayat "
        "percakapan. Daftar pesan tersebut dikirim ke model Gemini lewat pemanggilan llm.invoke(), "
        "kemudian respons teks model disimpan sebagai AIMessage dan ditampilkan pada layar "
        "menggunakan st.chat_message()."
    ),
    "4. Mengapa aplikasi perlu menyimpan riwayat percakapan menggunakan st.session_state?": (
        "Streamlit menjalankan ulang skrip Python dari awal setiap kali pengguna berinteraksi "
        "dengan widget. Penyimpanan riwayat di st.session_state mempertahankan daftar pesan "
        "lintas rerun sekaligus menjaga konteks percakapan multi-putaran saat dikirim ulang ke LLM."
    ),
    "5. Apa fungsi SystemMessage dalam mengatur perilaku chatbot?": (
        "SystemMessage menetapkan peran, batasan domain, gaya bahasa, serta aturan wajib "
        "yang harus dipatuhi model sebelum memproses pertanyaan pengguna, sehingga perilaku "
        "chatbot tetap fokus dan tidak menyimpang dari konteks."
    ),
    # Bagian 2.A Problem Identification (LabaGuard UMKM)
    "1. Permasalahan apa yang ingin diselesaikan melalui chatbot?": (
        "Pelaku UMKM penjual marketplace di Indonesia sering mengalami kerugian tersembunyi atau "
        "kebingungan menghadapi regulasi baru 2025 hingga 2026 karena menghitung margin hanya dari "
        "selisih harga jual dan HPP tanpa memperhitungkan biaya admin kanal, program promo atau "
        "gratis ongkir, biaya tetap per pesanan, voucher penjual, potongan otomatis PPh Pasal 22 "
        "sebesar 0,5% sesuai PMK Nomor 37 Tahun 2025, serta aturan PPh Final pada PP Nomor 20 "
        "Tahun 2026, NIB OSS, Sertifikasi Halal BPJPH, dan SPP-IRT."
    ),
    "2. Bagaimana kondisi atau proses yang berjalan saat ini?": (
        "Saat ini mayoritas pelaku UMKM menentukan harga jual secara perkiraan manual atau memakai "
        "spreadsheet sederhana yang statis, sementara informasi regulasi perpajakan dan perizinan "
        "tersebar di berbagai dokumen peraturan pemerintah, portal OSS, dan pengumuman marketplace."
    ),
    "3. Apa kendala atau kelemahan dari kondisi saat ini?": (
        "Perhitungan manual rentan keliru saat biaya persentase dan biaya tetap menumpuk pada "
        "harga diskon sehingga toko tetap merugi tanpa disadari. Di sisi regulasi, banyak pelaku "
        "UMKM belum mengetahui prosedur bebas potong PPh Pasal 22 bagi Orang Pribadi beromzet "
        "di bawah Rp500 juta maupun pembaruan syarat perizinan usaha."
    ),
    "4. Mengapa chatbot dapat menjadi salah satu solusi untuk permasalahan tersebut?": (
        "Chatbot berbasis LLM yang terintegrasi dengan tool kalkulator profit deterministik Python "
        "dan basis pengetahuan regulasi resmi (Hybrid RAG) memungkinkan pelaku UMKM bertanya "
        "dengan bahasa sehari-hari, memperoleh simulasi harga minimal anti-rugi yang akurat "
        "secara matematis, sekaligus mendapatkan rujukan regulasi yang terverifikasi."
    ),
    # Bagian 2.C Business Objectives (LabaGuard UMKM)
    "1. Apa tujuan utama chatbot yang akan dikembangkan?": (
        "Mengembangkan LabaGuard UMKM sebagai asisten AI Agentic RAG dan simulator profit "
        "anti-rugi yang memberikan perhitungan margin marketplace secara akurat serta konsultasi "
        "kepatuhan regulasi usaha UMKM Indonesia periode 2025 hingga 2026."
    ),
    "2. Apa manfaat chatbot bagi target pengguna?": (
        "Membantu pelaku UMKM menetapkan harga jual aman dan batas diskon maksimal sebelum "
        "mengikuti kampanye promo, memahami kewajiban pajak sesuai PMK 37/2025 dan PP 20/2026, "
        "serta mengetahui langkah praktis pengurusan NIB OSS RBA, Halal SEHATI BPJPH, dan SPP-IRT."
    ),
    "3. Bagaimana kelompok mengetahui bahwa chatbot berhasil mencapai tujuannya?": (
        "Keberhasilan diukur secara objektif menggunakan dataset evaluasi 30 skenario "
        "(data/eval_dataset_v2.json) melalui empat metrik kuantitatif (akurasi numerik, cakupan "
        "fakta regulasi dan legalitas, keterlacakan sitasi sumber, dan latensi respons) serta "
        "perbandingan tiga mode konfigurasi (Zero-Shot LLM, FAISS Vector RAG, dan Agentic RAG + Tools)."
    ),
}

PROJECT_SUMMARY_TEXT = (
    "LabaGuard UMKM adalah aplikasi AI Chatbot dan simulator keputusan bisnis berbahasa Indonesia "
    "yang dirancang untuk mengatasi risiko kerugian tersembunyi akibat potongan berlapis marketplace "
    "serta kesenjangan literasi regulasi usaha periode 2025 hingga 2026 bagi pelaku UMKM ritel, "
    "kuliner kemasan, dan penjual daring. Aplikasi ini menggabungkan tiga kemampuan inti: pertama, "
    "arsitektur Agentic RAG melalui LangChain create_agent dengan model tetap Google Gemini "
    "(gemini-3.5-flash, temperature 0,1) pada mode adaptif otomatis yang menyuntikkan konteks "
    "dokumen relevan sebelum generasi jawaban guna mencegah halusinasi, beserta empat tool khusus; "
    "kedua, mesin perhitungan deterministik Python (src/profit_engine.py) untuk menghitung HPP, "
    "potongan admin dan promo, PPh Pasal 22 0,5% (PMK Nomor 37 Tahun 2025), harga minimal "
    "anti-rugi, batas diskon aman, dan BEP bulanan tanpa kesalahan aritmetika; ketiga, sistem "
    "retrieval hibrida (FAISS Vector dengan embedding models/gemini-embedding-001 dan fallback "
    "otomatis TF-IDF lokal) atas 5 dokumen kurasi regulasi (NIB OSS, Halal BPJPH SEHATI, SPP-IRT, "
    "PP Nomor 20 Tahun 2026, PMK Nomor 37 Tahun 2025, dan strategi HPP), ditambah unggah PDF "
    "toko pengguna berbasis PyMuPDF serta pencarian web via SerpAPI atau DuckDuckGo. Antarmuka "
    "web Streamlit dirancang bersih khusus untuk pengguna akhir dalam dua tab terpadu (Konsultasi "
    "AI dan Simulator Harga & Anti-Rugi dengan grafik waterfall) tanpa pengaturan teknis model "
    "maupun API key di layar, sementara pengujian komparatif 3-mode (Zero-Shot, FAISS RAG, dan "
    "Agentic RAG + Tools) serta eksplorasi model dijalankan terpisah melalui skrip evaluasi dan "
    "notebook UAS."
)


# Table cell fills: table_index -> list of (row_idx, col_idx, value)
TABLE_CELL_FILLS: Dict[int, List[Tuple[int, int, str]]] = {
    # TBL[0]: Bagian 1.A Identifikasi Komponen Program (starter template Multazam)
    0: [
        (1, 2, "Kerangka kerja Python untuk membangun antarmuka web chatbot dan komponen interaktif secara cepat."),
        (2, 2, "Model bahasa besar (LLM) dari Google yang memproses masukan pengguna dan menghasilkan jawaban natural."),
        (3, 2, "Framework orkestrasi LLM untuk mengelola skema pesan, alur prompt, alat bantu (tools), dan RAG."),
        (4, 2, "Objek pesan instruksi sistem untuk menentukan peran, batasan domain, dan gaya jawaban chatbot."),
        (5, 2, "Objek pesan yang merepresentasikan pertanyaan atau masukan teks dari pengguna."),
        (6, 2, "Objek pesan yang menyimpan balasan atau respons yang dihasilkan oleh model AI."),
        (7, 2, "Penyimpanan status per sesi pada Streamlit agar riwayat percakapan tetap terjaga saat halaman rerun."),
        (8, 2, "Komponen kotak input chat di bagian bawah antarmuka untuk menerima pertanyaan baru dari pengguna."),
        (9, 2, "Komponen kontainer gelembung percakapan untuk merender pesan peran user maupun assistant secara rapi."),
        (10, 2, "Pemanggilan model LLM (llm.invoke) dengan mengirimkan rangkaian pesan agar menghasilkan respons."),
    ],
    # TBL[1]: Bagian 2.B User Identification
    1: [
        (1, 1, "Pelaku UMKM penjual marketplace (kuliner kemasan, fesyen, kerajinan), calon pebisnis mikro, dan pengelola toko online di Indonesia."),
        (2, 1, "Terbiasa menggunakan ponsel dan aplikasi marketplace, membutuhkan jawaban praktis berbahasa Indonesia, tetapi memiliki keterbatasan waktu untuk membaca dokumen hukum panjang."),
        (3, 1, "Simulasi harga jual dan batas diskon anti-rugi yang akurat, penjelasan cepat aturan pajak 2025 hingga 2026 (PMK 37/2025 dan PP 20/2026), serta panduan NIB, Halal, dan SPP-IRT."),
        (4, 1, "Salah hitung margin bersih karena potongan admin, gratis ongkir, biaya tetap, dan pajak menumpuk, serta bingung membedakan aturan pajak Orang Pribadi, PT Perorangan, dan CV/PT biasa."),
        (5, 1, "Profesional, santun, ringkas, mudah dipahami pelaku usaha awam, terstruktur dalam poin atau tabel angka yang jelas, dan berbasis sumber resmi."),
    ],
    # TBL[2]: Bagian 2.C Tabel Indikator Keberhasilan
    2: [
        (1, 1, "Akurasi perhitungan profit dan harga anti-rugi (Numerical Accuracy)"),
        (1, 2, "Target 100% sesuai rumus deterministik pada 10 skenario SIMULASI_PROFIT; terverifikasi offline 10/10 (100%, selisih 0,0) pada src/profit_engine.py."),
        (2, 1, "Akurasi pengambilan dokumen regulasi & legalitas (Retrieval Recall@3)"),
        (2, 2, "Target >= 90% dokumen sumber diharapkan muncul di Top-3; terverifikasi offline TF-IDF 20/20 (100%) dan siap diuji pada mode FAISS Vector saat API key aktif."),
        (3, 1, "Cakupan fakta regulasi 2025-2026, keterlacakan sitasi, dan latensi"),
        (3, 2, "Target cakupan fakta >= 0,85, citation rate >= 95%, serta demonstrasi unggul pada mode Agentic RAG + Tools dibanding Baseline Zero-Shot pada evaluasi live 30 skenario."),
    ],
    # TBL[3]: Bagian 2.D Scope and Feature Identification
    3: [
        (1, 1, "Konsultasi AI Adaptif Otomatis (Auto-Context Grounding)"),
        (1, 2, "Menjawab konsultasi regulasi dan strategi UMKM memakai Google Gemini (gemini-3.5-flash) dengan pra-pengambilan konteks dokumen wajib serta 4 tool di balik layar tanpa pengaturan teknis di UI pengguna."),
        (1, 3, "Menghasilkan jawaban yang akurat, bebas halusinasi, serta langsung siap pakai oleh pelaku UMKM tanpa kerumitan memilih model atau API key."),
        (2, 1, "Simulator Harga & Anti-Rugi Marketplace"),
        (2, 2, "Menghitung laba bersih, potongan admin/promo, biaya tetap, voucher, PPh 22 0,5% (dengan opsi bebas potong omzet <= Rp500 juta), harga impas, batas diskon aman, BEP, dan grafik waterfall."),
        (2, 3, "LLM murni sering keliru melakukan aritmetika bertingkat, sehingga perhitungan harus ditangani secara deterministik oleh Python."),
        (3, 1, "Basis Pengetahuan Regulasi + Unggah PDF Toko (PyMuPDF)"),
        (3, 2, "Mengindeks 5 dokumen regulasi kurasi 2025-2026 dan mendukung unggah dokumen PDF toko atau tarif milik pengguna di sidebar."),
        (3, 3, "Menyesuaikan konteks aturan toko atau pembaruan tarif marketplace terbaru milik pengguna secara instan tanpa mengubah kode."),
        (4, 1, "Pencarian Web Hibrida & Verifikasi Tautan"),
        (4, 2, "Menggunakan SerpAPI Google Search (opsional) dengan fallback otomatis ke DuckDuckGo serta ekstraksi isi tautan resmi via trafilatura."),
        (4, 3, "Menjembatani kebutuhan informasi dinamis di luar dokumen lokal dengan sumber web yang dapat ditelusuri ulang."),
        (5, 1, "Pipeline Evaluasi Ilmiah & Poster (Terpisah dari UI Pengguna)"),
        (5, 2, "Menjalankan pengujian empiris 3-konfigurasi (Zero-Shot, FAISS RAG, Agentic RAG + Tools) pada dataset 30 skenario melalui skrip evaluasi dan notebook UAS."),
        (5, 3, "Menyediakan bukti ilmiah Output 2 secara objektif sambil menjaga antarmuka pengguna web tetap sederhana dan bersih."),
    ],
    # TBL[4]: Bagian 3.A Information Requirement
    4: [
        (1, 1, "Produk Sambal Roa HPP Rp18.000 dijual Rp40.000 di marketplace (admin 8%, promo 4,5%, biaya tetap Rp1.250, PPh 22 0,5%). Berapa laba bersih dan batas diskon amannya?"),
        (1, 2, "Rumus net payout, gross-up harga minimal anti-rugi, komponen potongan kanal, tarif PPh 22 0,5%, serta batas diskon maksimal sebelum rugi."),
        (2, 1, "Bagaimana ketentuan PPh Pasal 22 sebesar 0,5% di marketplace menurut PMK Nomor 37 Tahun 2025, dan syarat bebas potong bagi UMKM?"),
        (2, 2, "Mekanisme pemungutan PPh 22 oleh marketplace yang ditunjuk, pengecualian WPOP beromzet gabungan <= Rp500 juta/tahun, dan kewajiban surat pernyataan omzet."),
        (3, 1, "Apa perbedaan masa berlaku PPh Final 0,5% pada PP Nomor 20 Tahun 2026 antara Orang Pribadi/PT Perorangan dan CV atau PT biasa?"),
        (3, 2, "Ketentuan PP Nomor 20 Tahun 2026 terkait sifat permanen tarif 0,5% bagi WPOP dan PT Perorangan, batas Koperasi 4 tahun, dan pengecualian badan usaha CV/PT baru."),
        (4, 1, "Apa syarat mengurus NIB OSS RBA dan sertifikasi halal gratis jalur SEHATI BPJPH untuk produk makanan kemasan?"),
        (4, 2, "Persyaratan modal usaha mikro OSS RBA risiko rendah, kriteria produk non-risk layak Self-Declare SEHATI di ptsp.halal.go.id, dan pendampingan P3H."),
        (5, 1, "Apakah produk bakso aci frozen dengan daya tahan 3 bulan di freezer cukup memakai izin SPP-IRT?"),
        (5, 2, "Batasan izin SPP-IRT (masa simpan > 7 hari suhu ruang dan pengecualian pangan beku/dingin yang wajib izin edar BPOM MD)."),
    ],
    # TBL[5]: Bagian 3.B Data Source Identification
    5: [
        (1, 1, "Prosedur NIB OSS RBA dan klasifikasi skala risiko usaha mikro"),
        (1, 2, "Peraturan Pemerintah PP 5/2021, PP 7/2021, dan portal resmi OSS BKPM"),
        (1, 3, "Dokumen Markdown terkurasi & halaman web resmi (HTTPS)"),
        (2, 1, "Ketentuan Wajib Halal BPJPH 2024-2026 dan jalur gratis SEHATI"),
        (2, 2, "Regulasi Jaminan Produk Halal & portal resmi BPJPH (ptsp.halal.go.id)"),
        (2, 3, "Dokumen Markdown terkurasi & PDF panduan/regulasi"),
        (3, 1, "Aturan SPP-IRT (15 digit) dan batas jenis pangan wajib BPOM MD"),
        (3, 2, "Peraturan BPOM terkait SPP-IRT & Dinas Kesehatan Kabupaten/Kota"),
        (3, 3, "Dokumen Markdown terkurasi"),
        (4, 1, "Aturan pajak UMKM terbaru (PP Nomor 20 Tahun 2026 & PMK Nomor 37 Tahun 2025)"),
        (4, 2, "Direktorat Jenderal Pajak (pajak.go.id) serta naskah PP 20/2026 dan PMK 37/2025"),
        (4, 3, "Dokumen Markdown terkurasi & pencarian web resmi"),
        (5, 1, "Struktur biaya marketplace, rumus HPP, gross-up pricing, dan skenario evaluasi"),
        (5, 2, "Dokumentasi tarif kanal e-commerce & dataset uji internal kelompok"),
        (5, 3, "Markdown panduan HPP, modul Python profit_engine, dan file JSON dataset evaluasi"),
    ],
    # TBL[6]: Bagian 3.C Data Inventory (preserve exact 4 rows)
    6: [
        (1, 1, "01_panduan_nib_oss.md, 02_sertifikasi_halal_bpjph.md, dan 03_izin_edar_spp_irt.md"),
        (1, 2, "Kurasi regulasi resmi OSS RBA, BPJPH, dan BPOM (folder data/knowledge_base/)"),
        (1, 3, "Markdown (.md)"),
        (1, 4, "Tersedia dan terindeks"),
        (2, 1, "04_pajak_umkm_pp20_2026_pmk37_2025.md dan 05_strategi_hpp_margin_marketplace.md"),
        (2, 2, "Kurasi peraturan DJP (PP 20/2026, PMK 37/2025) & panduan HPP marketplace"),
        (2, 3, "Markdown (.md)"),
        (2, 4, "Tersedia dan terindeks"),
        (3, 1, "eval_dataset_v2.json (30 soal) dan eval_dataset.json (20 soal)"),
        (3, 2, "Penyusunan internal kelompok berbasis regulasi & simulasi profit deterministik (folder data/)"),
        (3, 3, "JSON (.json)"),
        (3, 4, "Tersedia untuk uji sistem"),
        (4, 1, "Dokumen PDF unggahan pengguna & halaman web rujukan eksternal (pajak.go.id, oss.go.id)"),
        (4, 2, "Unggahan pengguna di sidebar (PyMuPDF) & web search (SerpAPI/DuckDuckGo + trafilatura)"),
        (4, 3, "PDF (.pdf) dan HTML/Teks Web"),
        (4, 4, "Tersedia dinamis saat runtime"),
    ],
    # TBL[7]: Bagian 3.D Data Exploration
    7: [
        (1, 1, "Teks regulasi terstruktur (Markdown), skenario evaluasi (JSON), parameter numerik kalkulator profit, dan dokumen PDF opsional."),
        (2, 1, "5 dokumen utama basis pengetahuan (44 bagian/chunks terindeks), 1 dataset evaluasi utama berisi 30 soal (10 Regulasi 2025-2026, 10 Legalitas UMKM, 10 Simulasi Profit), plus 1 dataset versi awal 20 soal."),
        (3, 1, "Markdown (.md), JSON (.json), serta PDF (.pdf) pada fitur unggah sesi pengguna."),
        (4, 1, "Bahasa Indonesia formal dan istilah baku regulasi serta keuangan UMKM Indonesia."),
        (5, 1, "Teks bersih berbasis UTF-8 dan langsung terbaca mesin; dokumen PDF diproses dengan ekstraktor PyMuPDF disertai penolakan otomatis bila kosong atau korup."),
        (6, 1, "Mencakup aspek legalitas inti (NIB, Halal, SPP-IRT), pajak 2025-2026 (PMK 37/2025, PP 20/2026), dan parameter perhitungan margin marketplace; tarif aktual toko dapat disunting pengguna."),
        (7, 1, "Mengacu pada regulasi tahun 2021 hingga 2026, termasuk Wajib Halal 2024-2026, PMK Nomor 37 Tahun 2025, dan PP Nomor 20 Tahun 2026 (berlaku 22 April 2026)."),
    ],
    # TBL[8]: Bagian 3.E Data Quality and Limitation (fill cols 2 and 3)
    8: [
        (1, 2, "Teks gagal diekstrak sehingga informasi dari dokumen PDF pengguna tidak masuk ke indeks pencarian RAG."),
        (1, 3, "Menerapkan validasi di HybridRAGRetriever.add_pdf() untuk mendeteksi PDF tanpa teks terbaca/korup serta menampilkan pesan error informatif agar pengguna mengunggah PDF berbasis teks."),
        (2, 2, "Chatbot berisiko memberi jawaban kurang tepat atau menebak angka biaya jika parameter input pengguna atau isi dokumen kurang rinci."),
        (2, 3, "Menginstruksikan AGENT_SYSTEM_PROMPT meminta kelengkapan parameter, memvalidasi input kalkulator profit, dan melengkapi konteks lewat tool web_search serta open_url."),
        (3, 2, "Peraturan lama (misalnya aturan pajak sebelum PP 20/2026 atau sebelum PMK 37/2025) dapat menyesatkan keputusan bisnis dan pajak UMKM."),
        (3, 3, "Menyusun basis pengetahuan kurasi terbaru 2025-2026 yang terpisah menurut topik serta mengaktifkan pencarian web resmi untuk memverifikasi pembaruan terkini."),
        (4, 2, "Variasi format antara Markdown ber-heading, PDF multi-halaman, dan halaman HTML menyulitkan pemotongan konteks yang seragam."),
        (4, 3, "Menyeragamkan pemrosesan dengan parser bagian Markdown, RecursiveCharacterTextSplitter (chunk 1000/overlap 200) untuk PDF PyMuPDF, dan trafilatura untuk konten web."),
        (5, 2, "Perbedaan angka tarif antar situs blog atau cache indeks FAISS lama dengan model embedding berbeda dapat memicu kesalahan pengambilan konteks."),
        (5, 3, "Memprioritaskan sumber resmi pemerintah, menyimpan manifest metadata kelas/model/dimensi embedding di indeks FAISS untuk mencegah cache usang, dan memakai nilai presisi dari input pengguna pada kalkulator."),
    ],
    # TBL[9]: Bagian 4.A Rancangan Proyek
    9: [
        (1, 1, "LabaGuard UMKM (Asisten Regulasi Usaha & Simulator Profit Marketplace Anti-Rugi)"),
        (2, 1, "Chatbot AI berbasis Agentic RAG dan kalkulator keuangan deterministik yang membantu UMKM Indonesia memahami regulasi 2025-2026 serta menghitung harga jual, potongan marketplace, pajak PPh 22, dan batas diskon agar tidak rugi."),
        (3, 1, "Kerugian tersembunyi pelaku UMKM saat berjualan dan berpromosi di marketplace akibat potongan bertingkat, serta kebingungan terhadap perubahan aturan pajak (PMK 37/2025, PP 20/2026) dan legalitas usaha (NIB, Halal, SPP-IRT)."),
        (4, 1, "Pelaku UMKM penjual marketplace (kuliner, fesyen, produk ritel), calon wirausaha mikro, dan pendamping UMKM di Indonesia."),
        (5, 1, "Menyediakan jawaban konsultasi regulasi yang terverifikasi sumbernya sekaligus perhitungan profit, breakeven, dan batas diskon aman secara presisi tanpa kesalahan hitung LLM."),
        (6, 1, "1) Tab Konsultasi AI adaptif otomatis berbasis Google Gemini (gemini-3.5-flash) tanpa pengaturan teknis di layar; 2) Tab Simulator Harga & Anti-Rugi + Grafik Waterfall + Rekomendasi AI; 3) Unggah PDF toko di sidebar & Pencarian Web; 4) Skrip Evaluasi Empiris 30 Skenario terpisah."),
        (7, 1, "5 dokumen regulasi terkurasi (NIB OSS, Halal BPJPH SEHATI, SPP-IRT, PP 20/2026, PMK 37/2025, Strategi HPP), PDF unggahan pengguna, dan hasil pencarian web resmi."),
        (8, 1, "Python 3.14, Streamlit, LangChain (create_agent & tools), Google Gemini (gemini-3.5-flash tetap untuk aplikasi pengguna; gemini-3.1-flash-lite & Groq opsional untuk eksperimen), Gemini Embeddings + FAISS, TF-IDF Fallback, PyMuPDF, SerpAPI/DDGS + Trafilatura, Matplotlib, Pytest."),
        (9, 1, "Berawal dari modifikasi kerangka chatbot starter menjadi arsitektur modular (src/profit_engine.py, src/rag_engine.py, src/agent.py, src/evaluator.py, app.py) dengan antarmuka pengguna akhir 2 tab yang bersih serta skrip evaluasi/poster otomatis."),
        (10, 1, "Ketergantungan fitur sintesis AI pada ketersediaan GEMINI_API_KEY di .env server dan kuota API eksternal, variasi tarif admin tiap kategori marketplace yang berubah sewaktu-waktu, serta kualitas PDF hasil scan."),
    ],
}


def fill_document(input_path: Path, output_path: Path) -> Dict[str, Any]:
    """Fill tugasLaporan.docx in-place while preserving template layout, header, logo, and table structure."""
    doc = Document(str(input_path))
    if len(doc.tables) != 1:
        raise ValueError(f"Expected 1 outer table, found {len(doc.tables)}")
    outer_cell = doc.tables[0].cell(0, 0)
    nested_tables = outer_cell.tables
    if len(nested_tables) != 10:
        raise ValueError(f"Expected 10 nested tables, found {len(nested_tables)}")

    # 1. Fill all nested tables strictly in place
    filled_cells = 0
    for tbl_idx, cell_specs in TABLE_CELL_FILLS.items():
        tbl = nested_tables[tbl_idx]
        for row_idx, col_idx, text in cell_specs:
            assert "\u2014" not in text, f"Em-dash found in TBL[{tbl_idx}] R{row_idx}C{col_idx}"
            target_cell = tbl.rows[row_idx].cells[col_idx]
            sibling_col = 0 if col_idx > 0 else 1
            sibling_cell = tbl.rows[row_idx].cells[sibling_col] if len(tbl.rows[row_idx].cells) > sibling_col else None
            _set_cell_text_preserving_format(target_cell, text, sibling_cell=sibling_cell)
            filled_cells += 1

    # 2. Fill dotted-line Q&A paragraphs cleanly
    paragraphs = list(outer_cell.paragraphs)
    replaced_questions: List[str] = []
    idx = 0
    while idx < len(paragraphs):
        p = paragraphs[idx]
        p_text = p.text.strip()
        if p_text in DOTTED_ANSWERS:
            answer = DOTTED_ANSWERS[p_text]
            assert "\u2014" not in answer, f"Em-dash found in answer for {p_text}"
            q_run = p.runs[0] if p.runs else None
            j = idx + 1
            first_replaced = False
            while j < len(paragraphs) and _is_dotted_placeholder(paragraphs[j].text):
                if not first_replaced:
                    _set_paragraph_text_preserving_format(
                        paragraphs[j],
                        answer,
                        template_run=q_run,
                        fallback_size_pt=11.0,
                    )
                    first_replaced = True
                else:
                    _remove_paragraph(paragraphs[j])
                j += 1
            if not first_replaced:
                raise RuntimeError(f"No dotted placeholder found immediately after: {p_text}")
            replaced_questions.append(p_text)
            idx = j
            continue
        idx += 1

    # 3. Fill Ringkasan Konsep Proyek long dotted paragraph
    summary_filled = False
    for p in list(outer_cell.paragraphs):
        if _is_dotted_placeholder(p.text):
            assert "\u2014" not in PROJECT_SUMMARY_TEXT
            # Match surrounding narrative font in Bagian 4.B
            ref_p = next(
                (cand for cand in outer_cell.paragraphs if "Narasi minimal mencakup" in cand.text),
                None,
            )
            ref_run = ref_p.runs[0] if (ref_p and ref_p.runs) else None
            _set_paragraph_text_preserving_format(
                p,
                PROJECT_SUMMARY_TEXT,
                template_run=ref_run,
                fallback_size_pt=11.0,
            )
            summary_filled = True
            break

    if not summary_filled:
        raise RuntimeError("Ringkasan Konsep Proyek dotted placeholder was not found.")

    doc.save(str(output_path))
    return {
        "filled_cells": filled_cells,
        "replaced_questions": len(replaced_questions),
        "summary_filled": summary_filled,
    }


def verify_template_preservation(original_path: Path, filled_path: Path) -> None:
    """Assert header, logo, outer border, table dimensions, zero leftover dots, and zero em-dashes."""
    with zipfile.ZipFile(original_path, "r") as z_orig, zipfile.ZipFile(filled_path, "r") as z_new:
        for preserved_member in ("word/media/image1.png",):
            assert z_orig.read(preserved_member) == z_new.read(preserved_member), (
                f"Embedded media changed: {preserved_member}"
            )
        hdr_orig = [n for n in z_orig.namelist() if n.startswith("word/header")]
        hdr_new = [n for n in z_new.namelist() if n.startswith("word/header")]
        assert hdr_orig == hdr_new, f"Header files changed: {hdr_orig} vs {hdr_new}"
        for h in hdr_orig:
            t_orig = "".join(ET.fromstring(z_orig.read(h)).itertext())
            t_new = "".join(ET.fromstring(z_new.read(h)).itertext())
            assert t_orig == t_new, f"Header text modified in {h}"

    d_orig = Document(str(original_path))
    d_new = Document(str(filled_path))
    for s_orig, s_new in zip(d_orig.sections, d_new.sections):
        assert len(s_orig.header.tables) == len(s_new.header.tables), "Header table count changed"
        for ht_orig, ht_new in zip(s_orig.header.tables, s_new.header.tables):
            rows_orig = [[c.text for c in r.cells] for r in ht_orig.rows]
            rows_new = [[c.text for c in r.cells] for r in ht_new.rows]
            assert rows_orig == rows_new, "Header table layout or content changed"

    # Top metadata paragraphs preserved
    for i in range(3):
        assert d_orig.paragraphs[i].text == d_new.paragraphs[i].text, (
            f"Top metadata P[{i}] modified unexpectedly"
        )

    assert len(d_new.tables) == len(d_orig.tables) == 1
    orig_nested = d_orig.tables[0].cell(0, 0).tables
    new_nested = d_new.tables[0].cell(0, 0).tables
    assert len(new_nested) == len(orig_nested) == 10

    for ti, (to, tn) in enumerate(zip(orig_nested, new_nested)):
        assert len(tn.rows) == len(to.rows), f"TBL[{ti}] row count changed"
        assert len(tn.columns) == len(to.columns), f"TBL[{ti}] col count changed"
        for ri, row in enumerate(tn.rows):
            for ci, cell in enumerate(row.cells):
                txt = cell.text.strip()
                assert txt, f"Empty cell remains at TBL[{ti}] R{ri}C{ci}"
                assert "\u2014" not in txt, f"Em-dash found at TBL[{ti}] R{ri}C{ci}"
                assert "...." not in txt, f"Placeholder dots at TBL[{ti}] R{ri}C{ci}"

    for pi, p in enumerate(d_new.tables[0].cell(0, 0).paragraphs):
        assert "\u2014" not in p.text, f"Em-dash found in paragraph P[{pi}]"
        assert "...." not in p.text, f"Dotted placeholder remains at P[{pi}]: {p.text!r}"

    # Verify XML parsability
    with zipfile.ZipFile(filled_path, "r") as z_new:
        ET.fromstring(z_new.read("word/document.xml"))


def main() -> None:
    import shutil
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_orig = Path(tmp_dir) / "orig.docx"
        shutil.copy2(DEFAULT_DOCX_PATH, tmp_orig)
        stats = fill_document(tmp_orig, DEFAULT_DOCX_PATH)
        verify_template_preservation(tmp_orig, DEFAULT_DOCX_PATH)
        print("OK:", stats)


if __name__ == "__main__":
    main()
