# Desain Pure End-User LabaGuard UMKM (`gemini-3.5-flash` + Auto-Context Grounding)

## 1. Tujuan dan Ruang Lingkup
- **Tujuan:** menjadikan antarmuka web [app.py](file:///d:/semester7/DataSains/chatbot/app.py) sebagai aplikasi produk jadi yang murni ditujukan bagi pelaku UMKM, menggunakan satu model tetap profesional (**Google Gemini `gemini-3.5-flash`**, `temperature=0.1`) yang dikonfigurasi langsung melalui `.env`, tanpa menampilkan pilihan provider/model, input API key, ataupun mode teknis ke layar pengguna akhir.
- **Batasan (Non-Goals):** tidak menghapus kemampuan evaluasi ilmiah 3-konfigurasi (`zero_shot`, `rag_only`, `agent_tools`) pada [src/agent.py](file:///d:/semester7/DataSains/chatbot/src/agent.py), [scripts/run_evaluation.py](file:///d:/semester7/DataSains/chatbot/scripts/run_evaluation.py), dan [bahanUAS.ipynb](file:///d:/semester7/DataSains/chatbot/bahanUAS.ipynb) agar pengujian dan Poster Ilmiah (Output 2) tetap berjalan penuh.

## 2. Pemilihan Pendekatan
Tiga opsi dipertimbangkan:
1. **Pendekatan 1 (Dipilih): `gemini-3.5-flash` + Auto-Context Grounding Berlapis (`mode="auto"`)**
   Sistem otomatis mendeteksi maksud pertanyaan pengguna, menyuntikkan potongan dokumen regulasi/PDF relevan sebelum generasi jawaban untuk mencegah halusinasi, tetap menyediakan 4 tool (termasuk kalkulator profit deterministik Python), serta menangani sapaan secara ringkas.
2. **Pendekatan 2: `gemini-3.5-flash` Pure Tool-Calling Agent**
   Mengandalkan model memutuskan pemanggilan tool sepenuhnya tanpa pra-pengambilan konteks dokumen. Berisiko melewati dokumen regulasi atau PDF toko baru pada pertanyaan kasual.
3. **Pendekatan 3: `gemini-3.1-flash-lite` + Auto-Context Grounding Berlapis**
   Lebih cepat sekitar 0,4 detik, namun ketajaman penalaran kasus gabungan pajak dan strategi harga masih di bawah `gemini-3.5-flash`.

Pendekatan 1 dipilih karena memberikan keseimbangan terbaik antara kestabilan faktual, konsistensi rujukan dokumen toko/regulasi, serta kecepatan respons.

## 3. Arsitektur Antarmuka Pengguna Akhir
- **Dua Tab Utama:**
  1. **Konsultasi AI:** empat pertanyaan cepat siap uji, percakapan bersih, dan bagian **Sumber Rujukan** dengan nama dokumen resmi atau tautan eksternal yang mudah dibaca (tanpa trace JSON parameter tool maupun metrik developer).
  2. **Simulator Harga & Anti-Rugi:** perhitungan profit marketplace deterministik, ketentuan PPh Pasal 22 0,5% (PMK Nomor 37 Tahun 2025) beserta opsi bebas potong omzet di bawah Rp500 juta, grafik waterfall, dan rekomendasi strategi AI.
- **Sidebar Bersih:** ringkasan cakupan layanan, unggah dokumen PDF toko atau aturan usaha untuk dirujuk asisten, dan tombol **Mulai Percakapan Baru**. Tidak ada pemilih model, kolom API key, maupun radio mode pembanding.
