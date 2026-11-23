# DESIGN.md: Arah Visual & Sistem Desain LabaGuard UMKM

> **Status: Usulan Arah Visual untuk Konfirmasi Pengguna**
> Dokumen ini menjadi acuan tunggal untuk perombakan antarmuka Streamlit (`app.py`), grafik hasil eksperimen (`scripts/generate_poster_charts.py`), dan Poster Ilmiah (`poster/poster_ilmiah_labaguard_umkm.html`). Implementasi UI dimulai setelah pengguna mengonfirmasi dokumen ini dan memilih mode `antislop`.

---

## 1. Identitas & Karakter Visual

- **Nama Produk:** LabaGuard UMKM
- **Kepribadian Visual:** Buku kas modern dan meja kerja konsultan bisnis Nusantara. Tampil tenang, terstruktur, tegas pada angka rupiah, dan cepat dipindai tanpa kesan template SaaS gelap atau gradasi teknologi generik.
- **Alasan Pemilihan Karakter:** Pelaku UMKM membuka alat hitung dan konsultasi bisnis untuk mengambil keputusan harga yang berdampak langsung ke arus kas harian. Kertas kerja bernuansa gading hangat (`#FBF9F5`) dengan aksen hijau zamrud gelap (`#0F5132`) mengurangi kelelahan mata saat memeriksa banyak angka dan memisahkan secara tegas antara zona aman (profit) dan zona rugi.

---

## 2. Mode Surface (`impeccable`) & Dials (`antislop`)

- **Mode Antarmuka Aplikasi (`app.py`):** **Operate**
  Fokus pada kecepatan menyelesaikan tugas, keterbacaan angka finansial, konsistensi antar tab, kejelasan status perhitungan, serta kemudahan pengoperasian di laptop maupun ponsel.
- **Mode Poster Ilmiah (`poster/poster_ilmiah_labaguard_umkm.html`):** **Read**
  Fokus pada struktur baca ilmiah yang dapat dipindai dalam waktu kurang dari 60 detik oleh dosen penguji: hierarki judul, alur metodologi, diagram arsitektur, dan data bukti pengujian menjadi pusat perhatian.
- **Dials `antislop`:**
  - `ENERGY: 2` (Tegas dan terukur; menghindari halaman yang terlalu datar sekaligus menghindari efek visual berlebihan.)
  - `RHYTHM: 2` (Komposisi bervariasi sesuai kebutuhan fungsi tiap tab: ruang percakapan di Tab 1, tata letak dua kolom input-hasil di Tab 2, dan papan evaluasi berstruktur tabel-grafik di Tab 3.)
  - `MOTION: 1` (Minimalis dan fungsional; hanya transisi status ringan pada fokus keyboard dan pergantian state tanpa animasi melayang atau memantul.)

---

## 3. Palet Warna (Tervalidasi WCAG AA >= 4.5:1)

### 3.1 Palet Aplikasi Streamlit & Poster

| Token | Nilai Hex | Peran & Tujuan Penggunaan | Rasio Kontras Teks |
| :--- | :--- | :--- | :--- |
| `--bg-canvas` | `#FBF9F5` | Latar utama aplikasi (Warm Ivory) agar nyaman dibaca lama | Dasar permukaan |
| `--bg-surface` | `#FFFFFF` | Kartu metrik, wadah chat asisten, dan panel formulir | Dasar permukaan |
| `--border-subtle` | `#E2DDD5` | Garis pemisah kartu dan tabel yang jelas tanpa bayangan berat | Dekoratif / pemisah |
| `--text-primary` | `#14221F` | Teks utama dan label formulir (Deep Forest Ink) | > 14:1 di `#FBF9F5` & `#FFFFFF` |
| `--text-secondary` | `#475551` | Teks pendukung, keterangan rumus, dan metadata sitasi (Muted Slate Green) | > 6.5:1 di `#FBF9F5` & `#FFFFFF` |
| `--accent-primary` | `#0F5132` | Tombol aksi utama, indikator tab aktif, dan penanda sitasi resmi (Deep Emerald) | Teks `#FFFFFF` > 9:1 |
| `--status-safe-fg` / `--status-safe-bg` | `#047857` / `#ECFDF5` | Status `PROFIT_AMAN` (margin bersih >= 10%) | > 5.0:1 |
| `--status-warn-fg` / `--status-warn-bg` | `#B45309` / `#FFFBEB` | Status `PROFIT_TIPIS` (margin > 0% dan < 10%) dan peringatan pajak | > 4.6:1 |
| `--status-danger-fg` / `--status-danger-bg` | `#B91C1C` / `#FEF2F2` | Status `RUGI` (laba bersih <= Rp0) dan pesan error input | > 5.8:1 |

### 3.2 Palet Grafik Ilmiah (Ramah Buta Warna / Okabe-Ito & ColorBrewer)

Digunakan konsisten di `scripts/generate_poster_charts.py`, Tab 3 aplikasi, dan Poster Ilmiah:
- **Baseline Zero-Shot LLM:** `#64748B` (Slate Grey netral)
- **FAISS Vector RAG:** `#0284C7` (Sky/Ocean Blue)
- **LabaGuard Agentic RAG + Tools:** `#0F766E` (Deep Teal)
- **Garis Ambang / Sorotan Kritis:** `#D97706` (Amber)

*Catatan konsistensi aksesibilitas grafik:* Setiap seri data tidak hanya dibedakan oleh warna, tetapi juga dilengkapi label angka langsung di atas batang (*direct data labels*) dan pola/bentuk penanda berbeda pada grafik *scatter*.

---

## 4. Tipografi

1. **Font Utama (Heading & Body UI):** `Plus Jakarta Sans` (cadangan sistem: `-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`).
   - *Alasan pemilihan:* Dirancang dengan keterbacaan tinggi untuk kata-kata Bahasa Indonesia serta memiliki proporsi huruf yang modern dan bersih di ukuran kecil maupun judul besar.
2. **Font Angka & Kode (`tabular-nums`):** `IBM Plex Mono` (cadangan: `"Consolas", monospace`).
   - *Alasan pemilihan:* Dipakai khusus untuk seluruh nominal Rupiah, persentase potongan, skor retrieval, dan rumus HPP/BEP agar digit satuan hingga jutaan sejajar vertikal saat membandingkan biaya. Tidak dipakai untuk judul besar bergaya terminal.

### Skala Hierarki Tipografi Aplikasi
- Judul aplikasi: `1.5rem` sampai `1.85rem` (`font-weight: 700`)
- Judul bagian / tab: `1.15rem` (`font-weight: 600`)
- Teks isi dan gelembung chat: `0.95rem` sampai `1.0rem` (`line-height: 1.6`)
- Nilai kartu metrik utama: `1.35rem` (`font-weight: 700`, `IBM Plex Mono`, `tabular-nums`)
- Label kolom dan sitasi sumber: `0.8rem` sampai `0.85rem` (selalu kontras >= 4.5:1)

---

## 5. Komposisi Tata Letak & Pola Interaksi

1. **Tab 1: Asisten Chat Agent**
   - Bagian atas menampilkan ringkasan singkat tujuan alat dan 4 tombol pertanyaan siap uji (*Quick Prompts*) untuk demo.
   - Gelembung chat membedakan pesan pengguna dan asisten dengan batas tegas (`border-left: 3px solid #0F5132` pada respons asisten) tanpa gradasi mencolok.
   - Di bawah setiap respons asisten tersedia dua expander opsional: `Jejak Tool & Bukti Perhitungan` dan `Sumber Rujukan Dokumen`.
   - Sidebar menampung konfigurasi mode perbandingan (`Agentic RAG + Tools`, `FAISS RAG`, `Zero-Shot`), unggah PDF tambahan (`PyMuPDF`), dan status API Key.
2. **Tab 2: Simulator Harga & Anti-Rugi**
   - Kolom kiri berisi *preset* kanal jual (diberi label jelas sebagai template awal yang dapat diedit sesuai biaya toko pengguna) dan input komponen HPP, harga jual, voucher, biaya admin %, biaya promo %, biaya tetap per order, serta opsi PPh Pasal 22 0,5% (PMK 37/2025).
   - Kolom kanan menampilkan kartu status margin (`PROFIT_AMAN` / `PROFIT_TIPIS` / `RUGI`), 4 metrik inti, grafik *waterfall* pembagian harga jual menjadi potongan dan laba bersih, serta tombol **Analisis Strategi dengan AI**.
3. **Tab 3: Lab Evaluasi & Bukti Ilmiah**
   - Menampilkan ringkasan eksekusi nyata dari `results/eval_results.json`.
   - Jika file hasil belum tersedia, menampilkan *empty state* jujur berisi langkah menjalankan `python scripts/run_evaluation.py`.

---

## 6. Aturan Anti-Slop, Kejujuran Data, & Aksesibilitas Wajib

1. **Larangan Pola Slop:**
   - Nol gradasi biru-ungu, biru-cyan, atau efek *glow* dekoratif pada kartu dan tombol.
   - Nol *capsule badge* bertuliskan `"AI Powered"`, `"Beta"`, atau `"Revolutionary"`.
   - Nol tanda baca em-dash (`\u2014`) di seluruh teks antarmuka, pesan chat default, dan poster; gunakan koma, titik, atau titik dua.
   - Nol angka atau statistik buatan; jika data eksperimen belum dijalankan, tampilkan status kosong secara jujur.
   - Tidak ada tombol atau tautan navigasi mati; seluruh kontrol memiliki aksi nyata atau dihapus.
2. **Standar Aksesibilitas & Responsivitas Mobile (`<= 768px`):**
   - Tidak ada *horizontal overflow* di layar ponsel maupun desktop.
   - Seluruh tombol, tab, input angka, dan elemen interaktif memiliki tinggi area sentuh minimal `44px`.
   - Setiap elemen interaktif memiliki indikator `:focus-visible` (`outline: 2px solid #0F5132; outline-offset: 2px`) agar navigasi keyboard (`Tab`, `Enter`, `Space`) jelas terlihat.
   - Seluruh kolom formulir memiliki label teks yang terlihat jelas di atas/samping input (tidak mengandalkan placeholder sebagai satu-satunya label).
3. **Ketahanan State UI (`R-27`):**
   - **Empty state:** Pesan penyambut informatif saat riwayat chat kosong atau file `results/eval_results.json` belum ada.
   - **Loading state:** Indikator proses jelas saat agent memanggil tool RAG, kalkulator, pencarian web, atau ekstraksi PDF.
   - **Error state:** Pesan error ramah pengguna yang mudah ditindaklanjuti ketika API key kosong, kuota tercapai, PDF rusak/tanpa teks, atau input biaya melebihi batas valid (< 100%).
