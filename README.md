# LabaGuard UMKM

Asisten AI berbasis Agentic RAG dan simulator kalkulasi profit anti-rugi untuk pelaku Usaha Mikro, Kecil, dan Menengah (UMKM) di Indonesia. Proyek ini menggabungkan pencarian regulasi usaha tahun 2025 hingga 2026 dengan mesin perhitungan margin marketplace deterministik dalam satu antarmuka Streamlit.

## Tujuan dan Target Pengguna

Pelaku usaha mikro dan penjual online sering mengalami margin tergerus di lokapasar karena potongan berlapis: komisi admin kategori, biaya program promo atau gratis ongkir, voucher penjual, biaya tetap per pesanan, dan pemotongan PPh Pasal 22 sebesar 0,5%. Di samping itu, pembaruan aturan perpajakan UMKM dan penegakan kewajiban sertifikasi halal membutuhkan rujukan hukum yang tepat.

Target pengguna sistem ini terdiri dari tiga kelompok:

1. Penjual UMKM online dan usaha kuliner rumahan yang perlu menghitung harga jual minimum anti-rugi, batas diskon aman, dan kewajiban pajak marketplace.
2. Pendamping UMKM, inkubator bisnis, dan mahasiswa kewirausahaan yang mendampingi penyusunan harga jual dan kepatuhan izin usaha dasar.
3. Penguji atau penilai proyek Sains Data yang memeriksa orkestrasi LangChain Agent, keterbukaan konteks RAG, jejak pemanggilan tool, dan hasil pengujian komparatif.

## Cakupan Regulasi dan Basis Pengetahuan

Basis pengetahuan di `data/knowledge_base/` terdiri dari lima dokumen Markdown terkurasi:

1. `01_panduan_nib_oss.md`: Kriteria modal dan omzet UMK menurut PP Nomor 7 Tahun 2021 serta pendaftaran NIB OSS RBA risiko rendah.
2. `02_sertifikasi_halal_bpjph.md`: Penahapan wajib halal BPJPH pada periode 2024 hingga 2026 dan program Sertifikasi Halal Gratis (SEHATI) jalur Self-Declare melalui P3H/LP3H di `ptsp.halal.go.id`.
3. `03_izin_edar_spp_irt.md`: Ketentuan pangan kering masa simpan di atas 7 hari suhu ruang untuk SPP-IRT 15 digit, syarat Sertifikat PKP Dinas Kesehatan, dan batas wajib izin BPOM MD/ML untuk frozen food.
4. `04_pajak_umkm_pp20_2026_pmk37_2025.md`:
   - **PMK Nomor 37 Tahun 2025**: Penunjukan marketplace sebagai pemungut PPh Pasal 22 sebesar 0,5% dari peredaran bruto, beserta pembebasan bagi pedagang Orang Pribadi beromzet di bawah Rp500 juta per tahun yang menyampaikan surat pernyataan status omzet.
   - **PP Nomor 20 Tahun 2026** (perubahan PP Nomor 55 Tahun 2022, berlaku mulai 22 April 2026): Tarif PPh Final 0,5% tanpa batas waktu (permanen) bagi Wajib Pajak Orang Pribadi dan PT Perorangan hingga omzet Rp4,8 miliar per tahun, batas maksimal 4 tahun pajak untuk Koperasi, serta penghapusan skema PPh Final 0,5% bagi PT biasa, CV, Firma, dan BUMDes baru.
5. `05_strategi_hpp_margin_marketplace.md`: Perhitungan HPP per unit, struktur potongan marketplace, gross-up harga jual minimal, batas diskon aman, dan BEP bulanan.

## Pemetaan Komponen dari Notebook Praktikum

Seluruh komponen LabaGuard UMKM diturunkan dari `setup_and_verify.ipynb` dan `Langchain.ipynb`:

| Komponen / Pola Praktikum | Asal Notebook | Peran di LabaGuard UMKM |
| :--- | :--- | :--- |
| Python 3.14 & pemuatan `.env` | Kedua notebook | Lingkungan eksekusi utama dan konfigurasi `GEMINI_API_KEY`. |
| `gemini-3.1-flash-lite` (`ChatGoogleGenerativeAI`) | Kedua notebook | Model LLM default pada `src/agent.py`, Tab 1, Tab 2, dan evaluasi. |
| `models/gemini-embedding-001` (`GoogleGenerativeAIEmbeddings`) | `Langchain.ipynb` | Pembentukan embedding semantik basis pengetahuan dan PDF unggahan. |
| `FAISS` (`faiss-cpu`) | `Langchain.ipynb` | Indeks vektor lokal `data/faiss_umkm_index` dengan fallback TF-IDF otomatis. |
| `PyMuPDF` (`pymupdf`) | `Langchain.ipynb` | Ekstraksi teks PDF regulasi atau rincian biaya yang diunggah pengguna di sidebar. |
| `RecursiveCharacterTextSplitter` | `Langchain.ipynb` | Pemecahan dokumen Markdown dan PDF (chunk 900, overlap 150) dengan metadata sumber. |
| `create_agent` & `@tool` | `Langchain.ipynb` | Orkestrasi agent dengan 4 tool (`search_umkm_regulations`, `calculate_umkm_profit`, `web_search`, `open_url`). |
| `ddgs` & `trafilatura` | `Langchain.ipynb` | Pencarian web terkini dan ekstraksi teks bersih dari tautan resmi. |
| `streamlit==1.67.0` | `setup_and_verify.ipynb` | Antarmuka web responsif tiga tab di `app.py`. |

## Arsitektur dan Struktur Direktori

```text
Pengguna (Chat / PDF / Simulator)
   |
   v
Antarmuka Streamlit (app.py: Tab 1 Chat, Tab 2 Simulator, Tab 3 Lab Evaluasi)
   |
   +--> Mode Agentic (src/agent.py: create_agent + gemini-3.1-flash-lite)
   |       |--> search_umkm_regulations (src/rag_engine.py: FAISS / TF-IDF + PyMuPDF)
   |       |--> calculate_umkm_profit   (src/profit_engine.py: kalkulasi deterministik)
   |       |--> web_search                (ddgs)
   |       +--> open_url                  (trafilatura)
   |
   +--> Mode Simulator Langsung (Tab 2 -> src/profit_engine.py + analisis AI opsional)
```

Struktur direktori utama:

```text
chatbot/
├── app.py                              # Aplikasi Streamlit 3-tab sesuai DESIGN.md
├── DESIGN.md                           # Sistem desain visual, palet WCAG AA, dan aturan anti-slop
├── requirements.txt                    # Daftar dependensi Python 3.14
├── data/
│   ├── knowledge_base/                 # 5 dokumen regulasi dan strategi UMKM 2025-2026
│   ├── eval_dataset.json               # Dataset retrieval awal (20 soal)
│   └── eval_dataset_v2.json            # Dataset evaluasi komparatif (30 skenario, 3 kategori)
├── src/
│   ├── agent.py                        # LabaGuardAgent (create_agent, 4 @tool, 3 mode uji)
│   ├── rag_engine.py                   # HybridRAGRetriever (FAISS + fallback TF-IDF + PyMuPDF)
│   ├── profit_engine.py                # Mesin kalkulasi profit marketplace & BEP deterministik
│   ├── evaluator.py                    # Penilaian 3-konfigurasi, parser angka ID, Fact Coverage
│   ├── knowledge_base.py               # Loader Markdown dan retriever TF-IDF dasar
│   ├── chatbot.py                      # Modul chatbot kompatibilitas awal
│   └── calculator.py                   # Wrapper kompatibilitas kalkulator HPP/BEP awal
├── scripts/
│   ├── run_evaluation.py               # Benchmark live 3-konfigurasi ke results/eval_results.json
│   ├── generate_poster_charts.py       # Pembuat grafik SVG dan PNG 300 DPI dari eval_results.json
│   └── render_poster.py                # Verifikasi offline lokal dan generator HTML poster A2
├── poster/
│   └── poster_ilmiah_labaguard_umkm.html  # Poster ilmiah 5 bagian siap cetak A2 landscape
├── results/
│   └── offline_verification.json       # Hasil terukur Recall@3 TF-IDF & profit_engine lokal
├── notebooks/
│   └── labaguard_end_to_end.ipynb      # Notebook demonstrasi pipeline end-to-end
└── tests/                              # Rangkaian unit dan smoke test pytest
```

## Instalasi dan Setup Environment

1. Pastikan Python 3.14 terpasang dan pasang seluruh dependensi:

```bash
pip install -r requirements.txt
```

2. Buat file `.env` di root proyek (diabaikan oleh `.gitignore`) dan isi API key Gemini Anda:

```env
GEMINI_API_KEY=isi_api_key_gemini_anda_disini
```

Catatan operasional: tanpa `GEMINI_API_KEY`, Tab 2 (Simulator Harga & Anti-Rugi) dan pencocokan TF-IDF lokal tetap berjalan penuh, sedangkan fitur percakapan LLM di Tab 1 dan benchmark live API LLM tidak dapat memanggil Gemini API.

## Menjalankan Aplikasi Chatbot (`app.py`)

```bash
streamlit run app.py
```

Aplikasi memiliki tiga tab fungsional:

1. **Asisten Chat Agent**: Pemilihan mode (`Agentic RAG + Tools`, `FAISS Vector RAG`, `Zero-Shot LLM`), empat tombol pertanyaan siap uji, unggah PDF tambahan di sidebar (`PyMuPDF`), serta expander **Jejak Tool & Bukti Perhitungan** dan **Sumber Rujukan Dokumen**.
2. **Simulator Harga & Anti-Rugi**: Tiga preset kanal jual ilustratif yang dapat disunting sesuai biaya toko, toggle PPh Pasal 22 0,5% dan surat pernyataan omzet di bawah Rp500 juta (PMK 37/2025), status margin (`PROFIT_AMAN`, `PROFIT_TIPIS`, `RUGI`), grafik waterfall potongan harga jual, dan tombol **Analisis Strategi dengan AI**.
3. **Lab Evaluasi & Bukti Ilmiah**: Menampilkan hasil nyata dari `results/eval_results.json` beserta grafik perbandingan bila evaluasi live telah dijalankan, atau status kosong informatif beserta ringkasan `results/offline_verification.json`.

## Evaluasi Komponen Lokal, Benchmark Live, dan Poster Ilmiah

### 1. Verifikasi Offline Lokal dan Render Poster (Tanpa API Key)

Perintah berikut menjalankan pengukuran lokal nyata pada 20 soal regulasi/legalitas (TF-IDF `Recall@3`) dan 10 skenario `SIMULASI_PROFIT` (`profit_engine.py`), menyimpan hasil ke `results/offline_verification.json`, lalu merender `poster/poster_ilmiah_labaguard_umkm.html`:

```bash
python scripts/render_poster.py
```

Hasil verifikasi lokal saat ini pada `results/offline_verification.json`:

- TF-IDF `Recall@3` pada 20 soal regulasi dan legalitas: `100.00%` (`20/20`, masing-masing `10/10` untuk `REGULASI_2025_2026` dan `LEGALITAS_UMKM`).
- Akurasi numerik deterministik `profit_engine.py` pada 10 skenario `SIMULASI_PROFIT`: `100.00%` (`10/10` skenario lulus dalam toleransi `<= 0.05`, selisih maksimum `0.0000`).
- Perbandingan 3-konfigurasi API LLM (`Zero-Shot` vs `FAISS RAG` vs `LabaGuard Agentic`) dan kedua grafik SVG belum diisi angka karena `.env` belum memiliki `GEMINI_API_KEY`; poster menampilkannya sebagai status menunggu eksekusi live.

### 2. Benchmark Live 3-Konfigurasi dan Pembaruan Poster (Memerlukan `GEMINI_API_KEY`)

Setelah `GEMINI_API_KEY` diisi pada `.env`, jalankan tiga perintah berikut secara berurutan untuk mengisi `results/eval_results.json`, `results/eval_summary.csv`, grafik `results/chart_*.svg` dan `.png` 300 DPI, serta menyisipkan angka dan grafik live ke poster HTML:

```bash
python scripts/run_evaluation.py
python scripts/generate_poster_charts.py
python scripts/render_poster.py
```

Untuk mencetak poster ke PDF satu halaman, buka `poster/poster_ilmiah_labaguard_umkm.html` di Chrome atau Edge, tekan `Ctrl+P` (atau klik tombol **Cetak / Simpan PDF A2**), pilih kertas **A2 Landscape**, margin minimal, dan aktifkan opsi **Background graphics**. Sebelum presentasi atau pengumpulan, lengkapi slot `[Isi Nama Mahasiswa / NIM]` dan `[Isi Nama Dosen Pengampu]` di dalam poster.

## Pengujian Otomatis (`pytest`)

Jalankan seluruh rangkaian unit test dan smoke test Streamlit dengan perintah:

```bash
python -m pytest -v
```
