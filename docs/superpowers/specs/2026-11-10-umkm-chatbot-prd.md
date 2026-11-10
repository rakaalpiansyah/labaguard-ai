# Product Requirements Document (PRD): SAPA-UMKM
Sistem Asisten Perizinan dan Analitik Usaha Mikro Kecil Menengah Berbasis Retrieval-Augmented Generation (RAG)

## 1. Ringkasan Eksekutif & Latar Belakang Masalah

Pelaku Usaha Mikro, Kecil, dan Menengah (UMKM) di sektor makanan-minuman (F&B), kerajinan, dan ritel skala rumahan sering menghadapi dua kendala utama:
1. Kurangnya pemahaman terhadap prosedur legalitas usaha di Indonesia, meliputi pembuatan Nomor Induk Berusaha (NIB) melalui OSS Berbasis Risiko, Sertifikasi Halal jalur Self-Declare (BPJPH), izin edar pangan olahan rumah tangga (SPP-IRT), serta ketentuan Pajak Penghasilan Final UMKM (PP Nomor 55 Tahun 2022).
2. Kesalahan dalam menghitung Harga Pokok Penjualan (HPP), penentuan harga jual, dan perhitungan Titik Impas (Break-Even Point / BEP).

Penggunaan Large Language Model (LLM) standar tanpa basis pengetahuan khusus berisiko menghasilkan halusinasi pada aturan regulasi lokal dan ketidakakuratan perhitungan finansial. Oleh karena itu, proyek ini membangun SAPA-UMKM: chatbot berbasis LLM menggunakan Google Gemini (`google-genai==3.0.0`), orkestrasi konteks (`langchain==1.4.9`), dan antarmuka web (`streamlit==1.67.0`) yang menggabungkan Retrieval-Augmented Generation (RAG) pada dokumen panduan resmi UMKM dengan modul kalkulasi HPP/BEP deterministik.

Desain ini dirancang untuk memenuhi dua luaran wajib Big Project:
- Output 1 (AI Chatbot): Aplikasi web interaktif yang siap didemonstrasikan dan diuji langsung.
- Output 2 (Poster Ilmiah): Eksperimen terukur yang membandingkan performa LLM murni (Zero-Shot) terhadap LLM + RAG pada dataset uji terstandar (Golden QA Dataset).

---

## 2. Tujuan, Non-Tujuan, dan Batasan Proyek

### Tujuan (Goals)
1. Menyediakan antarmuka percakapan berbasis Streamlit yang menjawab pertanyaan regulasi perizinan UMKM (NIB, Halal Self-Declare, SPP-IRT, Pajak UMKM) berdasarkan dokumen rujukan resmi.
2. Menyediakan fitur kalkulasi cepat HPP, margin laba, dan BEP yang terintegrasi dengan analisis rekomendasi strategi dari LLM.
3. Menampilkan sumber rujukan dokumen (sitasi/konteks yang diambil) pada setiap jawaban terkait regulasi agar pengguna dan penguji dapat memverifikasi keabsahan respons.
4. Menyediakan skrip evaluasi otomatis (Evaluation Notebook / Script) untuk menghasilkan metrik kuantitatif dan grafik perbandingan guna kebutuhan Poster Ilmiah.

### Non-Tujuan (Non-Goals)
1. Sistem tidak melakukan pendaftaran langsung ke portal pemerintah (OSS atau Sihalal) secara otomatis karena tidak adanya akses API publik pemerintah.
2. Sistem tidak menyimpan laporan keuangan jangka panjang pengguna layaknya perangkat lunak akuntansi penuh (ERP/POS).
3. Sistem tidak melakukan fine-tuning bobot model, melainkan mengoptimalkan arsitektur RAG, embedding similarity, dan rekayasa prompt (System Prompting).

### Batasan Teknis (Constraints)
- Bahasa Pemrograman: Python 3.14
- SDK Model: `google-genai==3.0.0` (menggunakan model keluarga Gemini 2.5 Flash untuk generasi teks dan model embedding `gemini-embedding-001` atau TF-IDF/BM25 hybrid retriever lokal sebagai cadangan bebas kuota).
- Orkestrasi Prompt & Dokumen: `langchain==1.4.9` dan `langchain-core`.
- Antarmuka Pengguna: `streamlit==1.67.0`.

---

## 3. Target Pengguna & Persona

| Persona | Profil | Kebutuhan Utama |
| :--- | :--- | :--- |
| Pelaku Usaha Pemula (Mikro) | Pemilik usaha kuliner rumahan atau kerajinan yang belum memiliki izin usaha dan belum memisahkan keuangan usaha. | Mengetahui syarat dokumen NIB, alur daftar Halal gratis (Sehati), syarat PIRT, dan cara menghitung modal per porsi/produk. |
| Mahasiswa / Pengelola Inkubator Bisnis | Pendamping UMKM atau mahasiswa kewirausahaan yang mengedukasi pelaku usaha binaan. | Membutuhkan rujukan cepat aturan pajak UMKM (bebas pajak omzet di bawah Rp500 juta per tahun bagi orang pribadi) dan simulasi kelayakan harga. |
| Dosen Penguji / Reviewer | Akademisi Sains Data yang menilai aspek metodologi LLM dan validitas eksperimen. | Melihat bukti integrasi LLM nyata, transparansi retrieval konteks, serta metrik evaluasi terukur antara model baseline dan model usulan. |

---

## 4. Evaluasi Pendekatan Arsitektur (Approaches Considered)

Sebelum menetapkan desain akhir, tiga alternatif pendekatan dianalisis:

### Pendekatan A: Zero-Shot Prompting Murni (Tanpa Basis Data Lokal)
Mengandalkan pengetahuan bawaan Gemini hanya dengan instruksi sistem (system instruction).
- Kelebihan: Implementasi paling cepat dan latensi sangat rendah.
- Kekurangan: Rentan halusinasi pada detail syarat regulasi spesifik Indonesia (misalnya batas omzet bebas pajak PP 55/2022 atau kriteria Halal Self-Declare) dan kurang berbobot untuk metodologi Poster Ilmiah.

### Pendekatan B: Pure RAG Berbasis Dokumen Regulasi Resmi
Menyimpan dokumen panduan UMKM dalam basis pengetahuan terindeks, mengambil potongan teks paling relevan (top-k chunks), dan menyuntikkannya ke dalam prompt LLM.
- Kelebihan: Akurasi fakta tinggi, sumber jawaban dapat ditampilkan di antarmuka, dan metodologi eksperimen mudah diuji secara ilmiah.
- Kekurangan: Kurang presisi apabila pengguna meminta perhitungan angka HPP dan BEP secara langsung di dalam chat.

### Pendekatan C (Dipilih - Keputusan Desain): Hybrid RAG + Kalkulator Finansial Terstruktur
Menggabungkan pipeline RAG untuk pertanyaan regulasi/strategi bisnis dengan modul perhitungan deterministik Python untuk kalkulasi HPP dan BEP yang hasilnya dianalisis oleh LLM.
- Alasan Pemilihan: Menjawab masalah nyata UMKM dari sisi legalitas sekaligus finansial dasar, menghilangkan kesalahan hitung aritmatika LLM, serta memberikan bahan metodologi dan pengujian yang kaya untuk Poster Ilmiah.

---

## 5. Arsitektur Sistem & Alur Kerja (Workflow)

```
+-----------------------------------------------------------------------+
|                        PENGGUNA (Pelaku UMKM)                         |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                    ANTARMUKA STREAMLIT (app.py)                       |
|  - Tab 1: Asisten Chat Konsultasi UMKM (RAG + Memory Percakapan)      |
|  - Tab 2: Kalkulator HPP & BEP + Rekomendasi AI                       |
|  - Panel Samping: Pengaturan API Key, Transparansi Sumber Konteks     |
+-----------------+-----------------------------------+-----------------+
                  |                                   |
     (Pertanyaan Regulasi/Bisnis)            (Input Data Biaya & Harga)
                  |                                   |
                  v                                   v
+-----------------------------------+   +-------------------------------+
|       MODUL RETRIEVAL (RAG)       |   |  MODUL FINANSIAL DETERMINISTIK|
|  - Pemecahan Dokumen (Chunking)   |   |  - Hitung HPP per Unit        |
|  - Pencarian Kemiripan (Top-K)    |   |  - Hitung Margin & Laba Bersih|
|  - Basis Pengetahuan UMKM Lokal   |   |  - Hitung Titik Impas (BEP)   |
+-----------------+-----------------+   +---------------+---------------+
                  |                                     |
                  +------------------+------------------+
                                     |
                                     v
+-----------------------------------------------------------------------+
|              ORKESTRASI PROMPT LANGCHAIN (PromptTemplate)             |
|  - System Role: Konsultan UMKM Indonesia                              |
|  - Injeksi Konteks Dokumen / Hasil Kalkulasi + Riwayat Chat           |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                GOOGLE GENAI SDK (google-genai==3.0.0)                 |
|  - Model: gemini-2.5-flash                                            |
|  - Output: Jawaban Terstruktur + Sitasi Dokumen Rujukan               |
+-----------------------------------------------------------------------+
```

---

## 6. Spesifikasi Fungsional

### 6.1 Basis Pengetahuan (Knowledge Base) Domain UMKM
Terdiri dari dokumen terkurasi dalam direktori `data/knowledge_base/`:
1. `01_panduan_nib_oss.md`: Prosedur pendaftaran NIB melalui OSS Berbasis Risiko, klasifikasi KBLI usaha mikro, dan tingkat risiko usaha.
2. `02_sertifikasi_halal_bpjph.md`: Syarat dan alur Sertifikasi Halal gratis (program SEHATI / Self-Declare) untuk usaha mikro dan kecil melalui Pendamping Proses Produk Halal (P3H).
3. `03_izin_edar_spp_irt.md`: Kriteria pangan olahan yang boleh menggunakan SPP-IRT vs wajib BPOM, masa berlaku, dan syarat label kemasan.
4. `04_pajak_dan_keuangan_umkm.md`: Ketentuan PPh Final 0,5% (PP No. 55 Tahun 2022), batas omzet tidak kena pajak Rp500 juta/tahun untuk Wajib Pajak Orang Pribadi, dan prinsip pemisahan kas usaha.
5. `05_strategi_hpp_dan_pemasaran.md`: Rumus standar HPP usaha produksi/dagang, strategi penetapan harga (cost-plus pricing), dan langkah pemasaran digital dasar untuk UMKM.

### 6.2 Mesin Retrieval (RAG Engine)
- Membaca dokumen Markdown dari `data/knowledge_base/`.
- Memecah dokumen menjadi bagian-bagian terstruktur (per sub-bab/topik) beserta metadata judul dokumen dan bagiannya.
- Mendukung pencarian kemiripan menggunakan Gemini Embedding (`gemini-embedding-001` via `google-genai`) dengan fallback otomatis ke pencarian vektor TF-IDF / Cosine Similarity lokal agar sistem tetap berjalan cepat dan bebas hambatan kuota saat pengujian massal.

### 6.3 Antarmuka Pengguna (Streamlit)
1. **Halaman Chat Konsultasi**:
   - Riwayat percakapan interaktif (`st.chat_message` dan `st.chat_input`).
   - Tombol pertanyaan cepat (Quick Prompts) bagi pengguna baru atau saat demonstrasi di depan dosen.
   - Expander "Sumber Rujukan Dokumen" di bawah setiap jawaban asisten yang memperlihatkan potongan dokumen dan skor relevansi yang digunakan LLM.
2. **Halaman Kalkulator HPP & BEP Terintegrasi AI**:
   - Input biaya bahan baku, biaya operasional/tenaga kerja per batch, jumlah unit produksi, biaya tetap bulanan (sewa/listrik/alat), dan target margin/harga jual.
   - Menampilkan tabel metrik HPP per unit, laba per unit, dan BEP (dalam unit dan Rupiah).
   - Tombol "Analisis dengan AI" yang mengirimkan ringkasan angka tersebut ke Gemini untuk menghasilkan saran efisiensi biaya dan strategi harga jual.

---

## 7. Metodologi Pengujian & Evaluasi untuk Poster Ilmiah (Output 2)

Catatan pada tugas menyebutkan: *"Poster harus menampilkan hasil pengujian, bukan hanya promosi fitur."*
Untuk memenuhi syarat ini secara ilmiah, disiapkan dataset uji `data/eval_dataset.json` berisi 20 pertanyaan skenario nyata UMKM beserta kunci fakta (ground-truth facts) dan kategori topik.

### Skenario Eksperimen Komparatif
Membandingkan dua konfigurasi:
1. **Baseline (Zero-Shot LLM)**: Model menjawab pertanyaan hanya dengan prompt umum tanpa akses ke dokumen Knowledge Base.
2. **Proposed System (SAPA-UMKM RAG)**: Model menjawab dengan dukungan retrieval dokumen Knowledge Base dan prompt terstruktur.

### Metrik Evaluasi Kuantitatif
1. **Retrieval Hit Rate @K (Recall@3)**: Persentase pertanyaan uji di mana dokumen sumber yang benar berhasil ditemukan dalam 3 konteks teratas oleh retriever.
2. **Keyword / Fact Coverage Score (0.0 - 1.0)**: Proporsi fakta kunci wajib (seperti angka regulasi, nama dokumen, syarat spesifik) dari ground-truth yang termuat dengan benar di dalam respons model.
3. **Faithfulness / Groundedness Score (1 - 5)**: Penilaian kepatuhan jawaban terhadap fakta sumber (tidak mengarang aturan di luar rujukan).
4. **Average Response Latency (detik)**: Rata-rata waktu yang dibutuhkan sistem untuk menghasilkan jawaban.

Seluruh pengujian ini dieksekusi di dalam notebook eksperimen (`notebooks/evaluation_experiment.ipynb`) yang menghasilkan tabel ringkasan dan grafik perbandingan siap tempel ke dalam Poster Ilmiah.

---

## 8. Kerangka Isi Poster Ilmiah (Siap Pakai untuk Output 2)

1. **Judul**: Pengembangan Sistem Asisten Cerdas UMKM Berbasis Retrieval-Augmented Generation (RAG) dan Google Gemini untuk Konsultasi Legalitas serta Analisis Harga Pokok Penjualan.
2. **Latar Belakang & Tujuan**: Masalah literasi legalitas dan perhitungan HPP pada UMKM; tujuan membangun asisten berbasis pengetahuan terverifikasi untuk menekan halusinasi LLM.
3. **Metodologi & Arsitektur**: Diagram alur mulai dari kurasi dokumen regulasi UMKM, chunking & indexing, pencarian kemiripan konteks, orkestrasi prompt LangChain, hingga generasi respons dengan `gemini-2.5-flash`.
4. **Hasil Pengujian & Evaluasi**: Tabel komparasi Baseline vs SAPA-UMKM (RAG) pada metrik Recall@3, Fact Coverage Score, dan Latency beserta grafik batang per kategori topik (NIB, Halal, PIRT, Pajak, HPP).
5. **Kesimpulan & Referensi**: Peningkatan akurasi fakta regulasi menggunakan RAG dibanding Zero-Shot LLM murni, serta daftar pustaka regulasi resmi (PP 55/2022, Panduan OSS, BPJPH) dan referensi paper RAG (Lewis et al., 2020).
