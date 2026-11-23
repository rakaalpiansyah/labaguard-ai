# Spesifikasi Desain Sistem (PRD): LabaGuard UMKM

Asisten AI Agentic RAG dan Kalkulator Profit Anti-Rugi untuk Pelaku UMKM dan Penjual Online Indonesia.

Status Dokumen: Usulan Desain untuk Persetujuan Pengguna (Fase Brainstorming dan Perencanaan).

---

## 1. Ringkasan Eksekutif & Nama Produk

Pelaku Usaha Mikro, Kecil, dan Menengah (UMKM) di Indonesia, khususnya penjual di lokapasar (*marketplace*) seperti Shopee, Tokopedia, dan TikTok Shop serta usaha kuliner skala rumahan, saat ini menghadapi tekanan margin berlapis. Tanpa perhitungan struktur biaya yang presisi, harga jual yang tampak menguntungkan di atas kertas sering berakhir rugi bersih setelah dipotong biaya administrasi platform, biaya program promosi/gratis ongkir, voucher penjual, serta pemotongan PPh Pasal 22 sebesar 0,5% sesuai regulasi terbaru. Di saat yang sama, perubahan aturan perpajakan UMKM (PP Nomor 20 Tahun 2026 dan PMK Nomor 37 Tahun 2025) serta penegakan kewajiban sertifikasi halal BPJPH, NIB OSS, dan SPP-IRT menuntut pelaku usaha untuk memahami aturan hukum terkini agar usaha tidak terkena sanksi maupun potongan pajak yang seharusnya dapat dibebaskan.

Penggunaan Large Language Model (LLM) standar secara *zero-shot* memiliki dua kelemahan utama pada skenario ini: risiko halusinasi terhadap regulasi Indonesia terbaru tahun 2025 hingga 2026 dan kesalahan hitung aritmatika berlapis pada perhitungan persentase potongan *marketplace* dan harga impas.

**LabaGuard UMKM** (evolusi dari prototipe sebelumnya, SAPA-UMKM) dirancang sebagai sistem asisten cerdas yang menyatukan seluruh tahapan pengembangan pada notebook perkuliahan (`setup_and_verify.ipynb` dan `Langchain.ipynb`). Sistem ini memadukan orkestrasi LangChain Agent (`create_agent`) dengan model `gemini-3.1-flash-lite`, pencarian vektor semantik (`FAISS` dan `GoogleGenerativeAIEmbeddings`), pembacaan dokumen PDF pengguna (`PyMuPDF`), pencarian web langsung (`ddgs` dan `trafilatura`), serta mesin kalkulasi profit deterministik Python.

---

## 2. Pemetaan Kebutuhan Slide Big Project

Tabel berikut memetakan seluruh kriteria pada instruksi tugas Big Project (*LLM-Based AI Chatbot Development*) ke dalam komponen LabaGuard UMKM.

| Elemen Tugas Big Project | Kriteria pada Slide Tugas | Pemenuhan pada LabaGuard UMKM |
| :--- | :--- | :--- |
| Aturan Kelompok | Tim 2 sampai 3 mahasiswa, memilih 1 domain, disetujui dosen | Domain tunggal: **UMKM dan Bisnis** (slot anggota kelompok dan dosen pembimbing disiapkan di dokumen poster dan README). |
| Pilihan Domain | UMKM dan Bisnis | Fokus spesifik: perlindungan profitabilitas, penetapan harga jual anti-rugi, dan kepatuhan regulasi UMKM Indonesia 2025 hingga 2026. |
| Output 1.1 | Chat interface yang berfungsi dan terintegrasi dengan LLM | Aplikasi web `streamlit==1.67.0` (`app.py`) yang terintegrasi langsung dengan LangChain Agent (`create_agent`) dan model Gemini (`gemini-3.1-flash-lite`). |
| Output 1.2 | Tujuan serta target pengguna jelas | Tujuan menjaga profit anti-rugi dan kepatuhan regulasi, dengan tiga persona target terdokumentasi jelas di Bagian 4. |
| Output 1.3 | Mampu menjawab kebutuhan sesuai domain | Agent dibekali 4 tool khusus: RAG regulasi UMKM (`FAISS`), kalkulator profit dan harga jual *marketplace*, pencarian web (`ddgs`), dan ekstraktor halaman web (`trafilatura`). |
| Output 1.4 | Dapat didemonstrasikan dan diuji | Tersedia mode perbandingan interaktif di chat (Agentic RAG vs FAISS RAG vs Zero-Shot), simulator harga langsung, unggah PDF (`PyMuPDF`), serta 30 soal uji terstandar. |
| Output 1.5 | Dokumentasi singkat teknologi dan alur kerja | Terdokumentasi pada spesifikasi ini, `README.md`, diagram arsitektur, serta tampilan log pemanggilan tool dan sitasi di antarmuka. |
| Output 2.1 | Judul, latar belakang, dan tujuan | Poster ilmiah memuat judul formal, konteks tekanan margin dan regulasi UMKM 2025 hingga 2026, serta rumusan tujuan penelitian. |
| Output 2.2 | Metodologi dan pendekatan LLM | Menguraikan perbandingan empiris 3 konfigurasi: Baseline Zero-Shot LLM, FAISS Vector RAG, dan Agentic RAG + Profit Tools. |
| Output 2.3 | Arsitektur / cara kerja chatbot | Diagram alur end-to-end dari input pengguna, pemilihan tool oleh agent, retrieval vektor FAISS, komputasi deterministik, hingga generasi jawaban tersitasi. |
| Output 2.4 | Hasil pengujian dan evaluasi respons | Menampilkan metrik nyata hasil eksekusi dataset `data/eval_dataset_v2.json` beserta grafik perbandingan (bukan sekadar promosi fitur). |
| Output 2.5 | Kesimpulan dan referensi | Ringkasan temuan kuantitatif antar konfigurasi, keterbatasan sistem, serta daftar pustaka regulasi resmi pemerintah dan literatur RAG/ReAct. |
| Alur Target & Catatan | Identifikasi masalah -> Rancang solusi -> Bangun chatbot -> Uji & evaluasi -> Komunikasikan hasil secara ilmiah | Seluruh alur dijalankan berurutan; integrasi LLM nyata diverifikasi lewat eksekusi API live sebelum menyusun poster ilmiah final. |

---

## 3. Intent, Tujuan, Non-Tujuan, dan Anti-Tujuan

### Intent dan Tujuan (Goals)
1. Memberikan kalkulasi laba bersih, potongan *marketplace*, pajak PPh Pasal 22 (0,5%), harga jual minimum anti-rugi, batas diskon aman, dan titik impas (BEP) dengan akurasi numerik 100% baik melalui percakapan chat maupun tab simulator.
2. Menyediakan jawaban regulasi UMKM Indonesia terkini tahun 2025 hingga 2026 (PMK 37/2025, PP 20/2026, Wajib Halal BPJPH, NIB OSS, dan SPP-IRT) berbasis basis pengetahuan terindeks FAISS lengkap dengan sitasi sumber serta dukungan pencarian web untuk topik dinamis.
3. Menyatukan seluruh teknik dari `setup_and_verify.ipynb` (Prompt Engineering, Gemini SDK, Streamlit) dan `Langchain.ipynb` (Function Calling `create_agent`, `@tool`, `ddgs`, `trafilatura`, `PyMuPDF`, `RecursiveCharacterTextSplitter`, `GoogleGenerativeAIEmbeddings`, `FAISS`) dalam satu arsitektur modular yang rapi.
4. Menyediakan kerangka eksperimen 3-konfigurasi dan menghasilkan artefak Poster Ilmiah siap cetak (HTML/PDF) beserta grafik resolusi tinggi berbasis data pengujian nyata.

### Non-Tujuan (Non-Goals)
1. Sistem tidak terhubung langsung ke API internal akun toko Shopee, Tokopedia, TikTok Shop, portal OSS, SiHalal, atau DJP Online untuk mengubah data toko atau mendaftarkan izin secara otomatis.
2. Sistem tidak berfungsi sebagai perangkat lunak pembukuan akuntansi jangka panjang, manajemen stok gudang, atau kasir (POS).
3. Sistem tidak melakukan *fine-tuning* bobot model LLM, melainkan mengoptimalkan arsitektur RAG, pemanggilan tool deterministik (*tool calling*), dan perancangan prompt sistem.

### Anti-Tujuan (Anti-Goals)
Sistem dianggap gagal apabila tetap berfungsi secara teknis namun memunculkan kondisi berikut:
1. LLM mengarang angka perhitungan profit, persentase margin, atau harga jual impas secara manual tanpa memanggil mesin kalkulasi deterministik.
2. Chatbot memberikan informasi pajak lama yang sudah berubah (misalnya menyebut batas waktu PPh Final 0,5% Orang Pribadi hanya 7 tahun atau mengabaikan ketentuan pemotongan PPh 22 marketplace PMK 37/2025).
3. Antarmuka atau poster ilmiah menampilkan angka evaluasi atau klaim performa hasil karangan yang tidak berasal dari eksekusi skrip pengujian nyata.
4. Antarmuka web sulit dipakai di layar ponsel (terjadi *horizontal overflow*, tombol kecil di bawah 44px, atau kontras teks rendah).

---

## 4. Target Pengguna & Persona

| Persona | Profil Pengguna | Masalah & Kebutuhan Utama |
| :--- | :--- | :--- |
| Penjual UMKM Online & Kuliner Rumahan | Pemilik usaha mikro atau kecil (omzet di bawah Rp4,8 miliar/tahun) yang berjualan di *marketplace* dan/atau secara langsung. | Sering keliru menetapkan harga jual atau memberi voucher promo karena tidak menghitung potongan admin, biaya program promo, dan pajak 0,5%; bingung cara bebas potong pajak bagi omzet di bawah Rp500 juta dan syarat izin usaha dasar. |
| Pendamping UMKM / Mahasiswa Kewirausahaan | Mahasiswa, inkubator bisnis, atau pendamping lapangan yang membimbing pelaku usaha pemula. | Membutuhkan simulasi cepat berbagai skenario harga dan kanal jual, serta rujukan regulasi resmi yang dapat ditunjukkan sumbernya (sitasi dokumen maupun tautan web resmi). |
| Dosen Penguji / Reviewer Sains Data | Penilai proyek mata kuliah yang mengevaluasi kelayakan aplikasi chatbot dan validitas ilmiah poster. | Memerlukan bukti nyata integrasi LLM dan orkestrasi LangChain, keterbukaan konteks retrieval dan jejak pemanggilan tool, serta perbandingan metrik empiris antara baseline dan sistem usulan. |

---

## 5. Pendekatan yang Dipertimbangkan

Tiga rancangan arsitektur dievaluasi selama tahap brainstorming sebelum menetapkan pilihan final:

1. **Pendekatan 1: Upgrade Vector RAG + Kalkulator di Tab Terpisah**
   Mengubah retriever menjadi FAISS dan memperluas kalkulator hanya pada halaman simulator terpisah tanpa *agentic tool calling* di dalam chat. Pendekatan ini ringan dan berlatensi rendah, tetapi tidak memanfaatkan mekanisme `create_agent` dan function calling dari `Langchain.ipynb`, serta membuat pengguna yang mengetik soal hitungan langsung di kolom chat tetap rentan menerima kesalahan aritmatika LLM.
2. **Pendekatan 2: Agentic RAG + Tool Kalkulator Profit & Web Search di Streamlit (Dipilih)**
   Menjadikan LangChain Agent (`create_agent`) sebagai otak orkestrasi utama yang membungkus 4 tool terstruktur: pencarian basis pengetahuan regulasi FAISS (`search_umkm_regulations`), kalkulator profit dan harga jual deterministik (`calculate_umkm_profit`), pencarian web (`web_search`), dan ekstraksi halaman web (`open_url`). Antarmuka Streamlit menyediakan ruang chat agentik yang transparan beserta simulator harga interaktif dan lab evaluasi. Pendekatan ini dipilih karena menyatukan seluruh materi praktikum dosen, menghilangkan kesalahan hitung langsung dari percakapan, serta memungkinkan perbandingan ilmiah 3 tingkat konfigurasi untuk Output 2. Konsekuensinya berupa latensi sedikit lebih tinggi (sekitar 2 sampai 5 detik per giliran saat memanggil tool) dan perlunya mekanisme cadangan lokal apabila kuota API embedding atau koneksi pencarian web terganggu.
3. **Pendekatan 3: Backend FastAPI + Frontend Kustom Terpisah**
   Memakai arsitektur AI yang sama seperti Pendekatan 2, tetapi mengganti Streamlit dengan backend REST API dan antarmuka web kustom. Pendekatan ini ditolak karena keluar dari stack Streamlit yang ditetapkan pada `setup_and_verify.ipynb`, menambah kompleksitas menjalankan dua server saat demonstrasi kelas, dan mengurangi fokus waktu untuk pengujian eksperimental serta penyusunan poster.

---

## 6. Batasan Teknis & Penyelarasan Materi Praktikum Dosen

Seluruh komponen inti pada `setup_and_verify.ipynb` dan `Langchain.ipynb` dipetakan ke modul produksi LabaGuard UMKM sebagai berikut:

| Teknologi / Pola dari Notebook Dosen | Sumber Asal | Peran di LabaGuard UMKM |
| :--- | :--- | :--- |
| Python 3.14 & manajemen `.env` | Kedua notebook | Lingkungan eksekusi utama dan pemuatan `GEMINI_API_KEY` (opsional `GROQ_API_KEY`). |
| `gemini-3.1-flash-lite` via `ChatGoogleGenerativeAI` | `setup_and_verify.ipynb` & `Langchain.ipynb` | Model LLM utama untuk agent percakapan, analisis finansial, dan evaluasi tiga konfigurasi. |
| `GoogleGenerativeAIEmbeddings` (`models/gemini-embedding-001`) | `Langchain.ipynb` | Menghasilkan vektor semantik untuk basis pengetahuan regulasi UMKM dan dokumen PDF unggahan pengguna. |
| `FAISS` (`faiss-cpu`) | `Langchain.ipynb` | Penyimpanan dan pencarian kemiripan vektor lokal (`data/faiss_umkm_index`), dilengkapi fallback TF-IDF lokal jika API embedding gagal/kuota habis. |
| `PyMuPDF` (`import pymupdf`) | `Langchain.ipynb` | Mengekstrak teks dari file PDF panduan resmi atau dokumen biaya yang diunggah pengguna di sidebar Streamlit. |
| `RecursiveCharacterTextSplitter` | `Langchain.ipynb` | Memecah dokumen Markdown dan PDF menjadi potongan terstruktur beserta metadata sumber. |
| `create_agent` & `@tool` (`langchain.agents`, `langchain.tools`) | `Langchain.ipynb` | Orkestrasi agent yang memilih kapan memanggil tool RAG, kalkulator profit, atau pencarian web. |
| `ddgs` (`web_search`) & `trafilatura` (`open_url`) | `Langchain.ipynb` | Mengambil pembaruan tarif biaya admin marketplace terkini atau aturan baru di luar basis pengetahuan statis. |
| `streamlit==1.67.0` | `setup_and_verify.ipynb` | Antarmuka web interaktif multi-tab yang responsif untuk demonstrasi dan pengujian pengguna. |

---

## 7. Arsitektur Sistem & Spesifikasi Output 1 (AI Chatbot)

### 7.1 Diagram Alur Kerja Sistem

```text
+-----------------------------------------------------------------------------+
|                        PENGGUNA (Pelaku UMKM / Penguji)                     |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|                    ANTARMUKA WEB STREAMLIT (app.py)                         |
|  [Tab 1] Chat Agent + Upload PDF + Pilihan Mode (Agentic / RAG / Zero-Shot) |
|  [Tab 2] Simulator Harga & Margin Anti-Rugi + Grafik Waterfall Potongan     |
|  [Tab 3] Lab Evaluasi Ilmiah (Ringkasan Eksperimen 3-Konfigurasi Nyata)     |
+------------------+----------------------------------------+-----------------+
                   |                                        |
         (Pesan / PDF / Mode)                        (Input Numerik UI)
                   |                                        |
                   v                                        v
+--------------------------------------+     +--------------------------------+
|  ORKESTRATOR AGENT (src/agent.py)    |     |  MESIN PROFIT (profit_engine)  |
|  - create_agent + Prompt Sistem      |     |  - Validasi input > 0 / < 100% |
|  - ChatGoogleGenerativeAI            |     |  - Hitung net payout & profit  |
|    (gemini-3.1-flash-lite)           |     |  - Harga jual min & target     |
|  - Memori percakapan & Trace Tool    |     |  - Batas diskon aman & BEP     |
+---+---------------+--------------+---+     +---------------+----------------+
    |               |              |                         ^
    v               v              v                         |
+--------+    +-----------+   +-----------+                  |
| RAG    |    | Tool      |   | Web Tools |                  |
| FAISS  |    | Kalkulator|---+-----------+------------------+
| + TFIDF|    | Profit    |   | ddgs +    |
| PyMuPDF|    |           |   | trafilatura
+--------+    +-----------+   +-----------+
    |               |              |
    +---------------+--------------+
                    |
                    v
+-----------------------------------------------------------------------------+
|     OUTPUT: Jawaban Terstruktur + Sitasi Sumber + Log Pemanggilan Tool      |
+-----------------------------------------------------------------------------+
```

### 7.2 Kurasi Basis Pengetahuan Regulasi 2025 hingga 2026 (`data/knowledge_base/`)
Basis pengetahuan terdiri dari 5 dokumen Markdown terkurasi (menggantikan dokumen lama yang belum memuat aturan 2025 hingga 2026) serta dapat ditambah sementara oleh pengguna lewat unggahan PDF di antarmuka:
1. `01_panduan_nib_oss.md`: Kriteria UMK PP Nomor 7 Tahun 2021 (modal usaha mikro maksimal Rp1 miliar di luar tanah dan bangunan, omzet maksimal Rp2 miliar), syarat NIB perseorangan, dan alur OSS RBA gratis untuk risiko rendah.
2. `02_sertifikasi_halal_bpjph.md`: Kebijakan wajib halal produk makanan dan minuman serta perluasan penahapan ke produk terkait (obat, kosmetik, barang gunaan) pada periode 2024 hingga 2026, kriteria program SEHATI (Self-Declare) gratis BPJPH, dan alur verifikasi Pendamping P3H/LP3H melalui portal SiHalal (`ptsp.halal.go.id`).
3. `03_izin_edar_spp_irt.md`: Ketentuan izin edar P-IRT 15 digit untuk pangan olahan masa simpan lebih dari 7 hari suhu ruang, batas wajib BPOM MD untuk *frozen food*, syarat Sertifikat PKP Dinas Kesehatan, dan masa berlaku 5 tahun.
4. `04_pajak_umkm_pp20_2026_pmk37_2025.md`:
   - **PP Nomor 20 Tahun 2026** (berlaku mulai 22 April 2026 sebagai perubahan PP Nomor 55 Tahun 2022): Wajib Pajak Orang Pribadi (WPOP) dan PT Perorangan berhak atas tarif PPh Final 0,5% tanpa batas waktu (permanen) selama omzet tahunan tidak melebihi Rp4,8 miliar; Koperasi maksimal 4 tahun pajak; sedangkan PT non-perorangan, CV, Firma, dan BUMDes baru wajib memakai tarif umum pembukuan (entitas lama menyelesaikan sisa masa transisi). Batas omzet tidak kena pajak bagi WPOP tetap Rp500 juta per tahun, dan kewajiban lapor SPT Tahunan paling lambat 31 Maret tetap berlaku.
   - **PMK Nomor 37 Tahun 2025**: Penunjukan lokapasar (*marketplace*) sebagai pemungut PPh Pasal 22 sebesar 0,5% dari peredaran bruto/nilai invoice (di luar PPN dan PPnBM). Pedagang Orang Pribadi beromzet gabungan di bawah Rp500 juta per tahun dibebaskan dari potongan otomatis apabila menyampaikan surat pernyataan status omzet resmi melalui kanal marketplace atau sistem perpajakan (`pajak.go.id`).
5. `05_strategi_hpp_margin_marketplace.md`: Rumus HPP per unit, komponen potongan *marketplace* (komisi admin kategori, biaya program gratis ongkir/promo, biaya tetap per pesanan, voucher toko), cara menghitung harga jual minimum agar tidak rugi (*gross-up pricing*), batas diskon aman, serta BEP bulanan.

### 7.3 Spesifikasi Mesin Profit Deterministik (`src/profit_engine.py`)
Modul ini tetap mempertahankan kompatibilitas modul `src/calculator.py` yang sudah ada dan menyediakan perhitungan baru `MarketplaceProfitInput` serta `MarketplaceProfitResult` dengan rumus eksak berikut:

- `effective_price = selling_price - seller_voucher_rupiah`
  (Jika `effective_price <= 0`, sistem mengembalikan error validasi `ValueError` karena harga efektif setelah voucher tidak boleh nol atau negatif.)
- `marketplace_fee = effective_price * ((admin_pct + promo_pct) / 100) + fixed_fee_per_order`
- `pph22_tax = effective_price * 0.005` jika `apply_pph22_05_pct=True` (PMK 37/2025), selain itu `0.0`
- `net_payout = effective_price - marketplace_fee - pph22_tax`
- `net_profit = net_payout - hpp_per_unit`
- `net_margin_pct = (net_profit / effective_price) * 100`
- `total_variable_pct = (admin_pct + promo_pct + (0.5 if apply_pph22_05_pct else 0.0)) / 100`
  (Wajib memenuhi `total_variable_pct < 1.0`, jika `>= 1.0` maka naikkan `ValueError` karena mustahil balik modal pada persentase potongan 100% ke atas.)
- `min_breakeven_price = (hpp_per_unit + fixed_fee_per_order) / (1 - total_variable_pct)`
- `recommended_price`:
  - Jika `1 - total_variable_pct - (target_margin_pct / 100) > 0`: `(hpp_per_unit + fixed_fee_per_order) / (1 - total_variable_pct - (target_margin_pct / 100))`
  - Jika penyebut `<= 0`, kembalikan `None` beserta catatan bahwa target margin tersebut tidak dapat dicapai pada tingkat biaya admin saat ini.
- `max_safe_discount_pct`: persentase diskon maksimal dari `selling_price` agar `net_profit == 0`. Karena diskon menurunkan `effective_price = selling_price * (1 - d)`, kondisi impas terjadi saat `effective_price == min_breakeven_price`, sehingga `max_safe_discount_pct = max(0.0, (1 - (min_breakeven_price / selling_price)) * 100)` jika `selling_price > 0` dan `seller_voucher_rupiah == 0` (atau dihitung terhadap `effective_price` saat ini sebagai sisa ruang promo sebelum rugi: `max(0.0, ((effective_price - min_breakeven_price) / selling_price) * 100)`).
- `bep_units_monthly = fixed_monthly_cost / net_profit` jika `net_profit > 0`, selain itu `None`.
- Status kesehatan margin (`profit_status`):
  - `RUGI` jika `net_profit <= 0`
  - `PROFIT_TIPIS` jika `0 < net_margin_pct < 10.0`
  - `PROFIT_AMAN` jika `net_margin_pct >= 10.0`

### 7.4 Spesifikasi Antarmuka Pengguna Streamlit (`app.py`)
Antarmuka mengikuti arah visual pada `DESIGN.md` dengan tiga tab fungsional:
1. **Tab 1: Asisten Chat Agent**:
   - Pilihan mode demonstrasi di sidebar: `Agentic RAG + Tools (LabaGuard)`, `FAISS Vector RAG`, atau `Zero-Shot LLM`.
   - Riwayat percakapan interaktif, tombol pertanyaan cepat (*Quick Prompts*) yang langsung relevan dengan kasus margin dan regulasi 2025 hingga 2026, serta fitur unggah PDF (`PyMuPDF`) agar dokumen aturan atau rincian biaya tambahan dapat langsung diindeks ke sesi RAG.
   - Setiap jawaban asisten menampilkan expander **Jejak Tool & Bukti Perhitungan** (menunjukkan tool apa saja yang dipanggil beserta parameternya) dan **Sumber Rujukan Dokumen** (kutipan teks dan skor relevansi).
2. **Tab 2: Simulator Harga & Anti-Rugi**:
   - Pilihan *preset* kanal jual (Penjualan Langsung/WhatsApp, Marketplace Reguler, Marketplace + Program Promo) yang seluruh kolom biayanya dapat diedit langsung oleh pengguna sesuai biaya aktual toko mereka, lengkap dengan opsi toggle PPh Pasal 22 0,5% (PMK 37/2025) dan toggle surat pernyataan omzet di bawah Rp500 juta.
   - Menampilkan kartu status (`PROFIT_AMAN`, `PROFIT_TIPIS`, atau `RUGI`), metrik utama (Laba Bersih per Produk, Harga Jual Minimal Anti-Rugi, Harga Rekomendasi Target Margin, Batas Diskon Aman, dan BEP Bulanan), grafik *waterfall* rincian ke mana perginya uang dari Harga Jual sampai Laba Bersih, serta tombol **Minta Analisis Strategi AI** yang mengirim hasil kalkulasi ke model `gemini-3.1-flash-lite`.
3. **Tab 3: Lab Evaluasi & Bukti Ilmiah**:
   - Membaca file hasil evaluasi nyata `results/eval_results.json` dan menampilkan tabel metrik perbandingan 3 konfigurasi beserta grafik evaluasi.
   - Apabila `results/eval_results.json` belum ada, tab menampilkan *empty state* yang informatif beserta instruksi perintah untuk menjalankan skrip evaluasi (tanpa pernah menampilkan angka buatan).

---

## 8. Desain Eksperimen & Spesifikasi Output 2 (Poster Ilmiah)

### 8.1 Dataset Uji Terstandar (`data/eval_dataset_v2.json`)
Dataset evaluasi terdiri dari 30 skenario pertanyaan UMKM yang terbagi menjadi 3 kategori berimbang:
1. **Regulasi Terkini 2025 hingga 2026 (10 soal)**: Cakupan PMK 37/2025 (potongan PPh 22 marketplace 0,5% dan mekanisme surat pernyataan omzet < Rp500 juta), perubahan PP 20/2026 (permanensi PPh Final 0,5% untuk WPOP & PT Perorangan vs penghapusan untuk CV/PT biasa), serta penegakan wajib halal.
2. **Legalitas & Operasional UMKM (10 soal)**: Syarat NIB OSS RBA, batas modal mikro PP 7/2021, program SEHATI Self-Declare BPJPH, dan kriteria SPP-IRT vs BPOM.
3. **Simulasi Profit, Diskon Aman, Pajak & BEP (10 soal)**: Soal hitungan kasus nyata penjual online (misalnya HPP Rp25.000, harga jual Rp40.000, admin 8%, promo 4,5%, PPh 22 0,5%) dengan kunci jawaban numerik eksak (`expected_metrics`).

### 8.2 Konfigurasi Perbandingan dan Metrik Kuantitatif
Eksperimen dijalankan melalui `scripts/run_evaluation.py` dan notebook `notebooks/labaguard_end_to_end.ipynb` pada tiga konfigurasi yang memakai model dasar yang sama (`gemini-3.1-flash-lite`):
1. **Konfigurasi A (Baseline): Zero-Shot LLM** tanpa dokumen konteks dan tanpa tool kalkulasi.
2. **Konfigurasi B: FAISS Vector RAG** menggunakan `GoogleGenerativeAIEmbeddings` dan top-3 konteks dokumen regulasi, tanpa tool kalkulator maupun web search.
3. **Konfigurasi C (Sistem Usulan): LabaGuard Agentic RAG + Profit Tools** menggunakan `create_agent` dengan tool pencarian dokumen FAISS, kalkulator profit deterministik, dan pencarian web.

Metrik kuantitatif yang dihitung dan dilaporkan pada poster:
1. **Retrieval `Recall@3` (%)**: Perbandingan akurasi penemuan dokumen sumber yang benar antara `FAISS Vector Embedding` dan `TF-IDF Cosine` pada seluruh 20 soal regulasi dan legalitas.
2. **Fact Coverage Score (0.00 sampai 1.00)**: Proporsi kata kunci/fakta hukum wajib dari kunci referensi yang tercantum dalam jawaban model pada 20 soal regulasi.
3. **Numerical Accuracy (%)**: Persentase soal hitungan profit (10 soal) di mana nilai numerik kunci (laba bersih, harga minimal, atau BEP) pada jawaban model berada dalam toleransi relatif `<= 1%` terhadap hasil hitung eksak `profit_engine.py`.
4. **Citation / Groundedness Rate (%)**: Persentase jawaban pada soal regulasi yang menyertakan rujukan dokumen resmi atau sumber terverifikasi secara eksplisit.
5. **Average Response Latency (detik)**: Rata-rata waktu respons per pertanyaan untuk setiap konfigurasi.

Slot hasil eksperimen live sebelum eksekusi skrip: `[Menunggu hasil eksekusi evaluasi live]`.

### 8.3 Rancangan Grafik dan Struktur Poster Ilmiah (`poster/poster_ilmiah_labaguard_umkm.html`)
Mengikuti panduan `figure-designer`, skrip `scripts/generate_poster_charts.py` menghasilkan dua grafik vektor dan raster 300 DPI (`SVG` dan `PNG`) menggunakan palet ramah buta warna (*color-blind-safe*):
1. **Gambar 1 (`results/chart_accuracy_comparison.svg` / `.png`)**: *Grouped bar chart* yang membandingkan Fact Coverage (Regulasi 2025 hingga 2026), Fact Coverage (Legalitas Dasar), dan Numerical Accuracy (Simulasi Profit) pada ketiga konfigurasi (Zero-Shot vs FAISS RAG vs LabaGuard Agentic).
2. **Gambar 2 (`results/chart_tradeoff_latency.svg` / `.png`)**: Grafik *trade-off* (scatter/bar ganda) yang memvisualisasikan skor akurasi gabungan terhadap rata-rata latensi respons (detik) tiap konfigurasi, lengkap dengan anotasi langsung titik operasi optimal.

Poster ilmiah disusun dalam file HTML/CSS siap cetak ukuran A1/A2 (`poster/poster_ilmiah_labaguard_umkm.html`) dengan 5 blok utama sesuai foto tugas:
1. **Header, Judul, Latar Belakang, dan Tujuan** (termasuk identitas kelompok dan dosen penguji).
2. **Metodologi & Pendekatan LLM** (menjelaskan perbandingan 3 konfigurasi dan dataset uji 30 soal).
3. **Arsitektur & Cara Kerja LabaGuard UMKM** (diagram alur visual dari input pengguna hingga 4 tool agent).
4. **Hasil Pengujian & Evaluasi Respons** (tabel ringkasan hasil uji nyata dan 2 grafik SVG dari `results/`).
5. **Kesimpulan, Keterbatasan, dan Referensi** (daftar pustaka regulasi PP 20/2026, PMK 37/2025, PP 55/2022, PP 7/2021, UU JPH, serta referensi ilmiah Lewis et al. 2020 untuk RAG dan Yao et al. 2023 untuk ReAct).

---

## 9. Pembagian Keputusan & Daftar Konfirmasi Pengguna

### Keputusan Default Implementer (Sudah Ditetapkan di Desain)
- Tetap mempertahankan kompatibilitas impor `src/calculator.py` agar skrip lama tidak rusak saat migrasi ke `src/profit_engine.py`.
- Menggunakan fallback TF-IDF lokal secara otomatis di `src/rag_engine.py` hanya bila `GEMINI_API_KEY` tidak tersedia atau terjadi batas kuota API embedding, dengan penandaan mode fallback yang transparan di UI.
- Preset kanal di simulator menyediakan angka awal ilustratif yang diberi label jelas sebagai *template awal yang dapat diedit*, bukan klaim tarif tetap seluruh platform.

### Hal yang Perlu Konfirmasi Pengguna Sebelum Eksekusi Kode
1. Persetujuan dokumen desain ini (`2026-11-23-labaguard-umkm-design.md`), arah visual (`DESIGN.md`), dan rencana implementasi (`2026-11-23-labaguard-umkm-plan.md`).
2. Pilihan mode `antislop` untuk pekerjaan UI: Mode 1 (**DURING**, diterapkan langsung saat membangun UI) atau Mode 2 (**AFTER**, diaudit setelah UI selesai).
3. Ketersediaan `GEMINI_API_KEY` pada file `.env` untuk menjalankan demonstrasi live dan eksperimen evaluasi 3 konfigurasi Output 2.
4. Metode eksekusi rencana implementasi (**Subagent-driven** atau **Native**) serta opsional nama anggota kelompok dan dosen pengampu untuk dicantumkan pada header Poster Ilmiah.
