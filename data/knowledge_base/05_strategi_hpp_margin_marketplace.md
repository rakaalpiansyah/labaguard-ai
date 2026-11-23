# Panduan Perhitungan HPP, Margin Marketplace 2026, Break-Even Point (BEP), dan Pemasaran UMKM

## Konsep dan Rumus Harga Pokok Penjualan (HPP) Usaha Produksi
Harga Pokok Penjualan (HPP) atau *Cost of Goods Sold* (COGS) adalah seluruh biaya langsung yang timbul untuk memproduksi satu unit barang jadi yang siap dijual. Menghitung HPP dengan akurat adalah syarat mutlak agar pelaku UMKM tidak menjual rugi (*underpricing*).

Struktur biaya pembentuk HPP:
1. Biaya Bahan Baku Langsung (*Raw Materials Cost*): Total biaya seluruh bahan utama dan bahan pendukung yang habis digunakan dalam satu siklus produksi (batch).
2. Biaya Tenaga Kerja Langsung (*Direct Labor Cost*): Biaya upah yang dibayarkan kepada tenaga kerja yang langsung membuat produk per siklus produksi.
3. Biaya Overhead Pabrik Variabel (*Variable Overhead Cost*): Biaya kemasan (kemasan primer, sekunder, stiker label), gas elpiji, listrik per batch, atau biaya transportasi belanja bahan baku.

Rumus HPP per Unit:
```text
Total Biaya Produksi = Biaya Bahan Baku + Biaya Tenaga Kerja Langsung + Biaya Overhead Variabel
HPP per Unit = Total Biaya Produksi / Jumlah Unit Produk yang Dihasilkan
```

## Strategi Penetapan Harga Jual dan Simulasi Margin Marketplace 2026
Berjualan di marketplace (Shopee, Tokopedia, TikTok Shop, Lazada) memiliki struktur potongan yang berbeda jauh dibandingkan penjualan offline. Banyak seller UMKM merasa omzetnya tinggi, tetapi laba bersih justru minus karena tidak memperhitungkan seluruh komponen potongan platform dan pajak.

Komponen biaya per transaksi marketplace yang wajib dihitung:
1. **Voucher Penjual (`seller_voucher_rupiah`)**: Potongan harga yang ditanggung oleh penjual, sehingga membentuk harga jual efektif: `effective_price = selling_price - seller_voucher_rupiah`.
2. **Biaya Admin Marketplace (`admin_pct`)**: Persentase komisi dasar kategori produk yang dipotong platform dari harga jual efektif.
3. **Biaya Layanan / Program Promo (`promo_pct`)**: Persentase tambahan jika toko mengikuti program Gratis Ongkir Xtra, Cashback Xtra, atau kampanye tanggal kembar.
4. **Biaya Tetap per Pesanan (`fixed_fee_per_order`)**: Biaya proses order atau biaya penanganan tetap per transaksi (misalnya Rp1.250 atau Rp2.000 per pesanan).
5. **PPh Pasal 22 Marketplace (`apply_pph22_05_pct`)**: Berdasarkan PMK Nomor 37 Tahun 2025, marketplace memungut PPh Pasal 22 sebesar **0,5%** dari harga jual efektif bagi pedagang yang belum menyampaikan surat pernyataan omzet di bawah Rp500 juta atau yang omzetnya sudah melewati Rp500 juta per tahun.

Rumus Laba Bersih per Unit, Harga Impas Minimal, dan Batas Diskon Aman:
```text
effective_price = selling_price - seller_voucher_rupiah
marketplace_fee = effective_price * ((admin_pct + promo_pct) / 100) + fixed_fee_per_order
pph22_tax = effective_price * 0.005 (jika dipungut PPh 22 0,5%, atau 0 jika bebas pajak)
net_payout = effective_price - marketplace_fee - pph22_tax
net_profit = net_payout - hpp_per_unit
total_variable_pct = (admin_pct + promo_pct + (0.5 jika PPh 22 aktif)) / 100
min_breakeven_price = (hpp_per_unit + fixed_fee_per_order) / (1 - total_variable_pct)
```

Dari harga impas minimal tersebut, pelaku usaha dapat menghitung **Batas Diskon Aman Maksimal (`max_safe_discount_pct`)** sebelum laba per unit menjadi negatif (boncos):
- Jika tidak memakai voucher penjual (`seller_voucher_rupiah == 0`), batas diskon aman adalah persentase selisih harga jual terhadap harga impas minimal: `(1 - min_breakeven_price / selling_price) * 100%`.
- Jika sudah memakai voucher penjual (`seller_voucher_rupiah > 0`), batas diskon tambahan yang aman dihitung dari sisa ruang di atas harga impas: `((effective_price - min_breakeven_price) / selling_price) * 100%`.

## Metode Penetapan Harga Jual (*Cost-Plus Pricing*) dan Target Margin
Setelah HPP per unit dan total potongan kanal penjualan diketahui, tentukan harga jual menggunakan metode *Cost-Plus Pricing* atau *Target Margin Pricing*:
- Rumus Harga Jual Sederhana (penjualan langsung): `Harga Jual per Unit = HPP per Unit + (HPP per Unit x Target Margin %)`.
- Untuk penjualan marketplace dengan potongan persentase `total_variable_pct`, harga jual ideal perlu memperhitungkan biaya tetap pesanan dan target laba bersih agar margin tidak tergerus oleh biaya admin dan promo.
- Standar margin laba kotor untuk industri UMKM kuliner berkisar antara 30% hingga 50% untuk menutupi biaya operasional tetap bulanan.

## Analisis Titik Impas / Break-Even Point (BEP) Operasional
Break-Even Point (BEP) adalah kondisi di mana total pendapatan usaha sama persis dengan total pengeluaran, sehingga usaha tidak memperoleh laba dan tidak mengalami kerugian (balik modal operasional).

Komponen perhitungan BEP:
- Biaya Tetap Bulanan (*Fixed Cost*): Biaya yang wajib dibayar setiap bulan tanpa mempedulikan banyak atau sedikitnya produksi, seperti sewa tempat usaha, gaji pokok staf manajerial, biaya internet, dan penyusutan alat.
- Margin Kontribusi per Unit: Selisih antara penerimaan bersih per unit dengan HPP per unit. Pada penjualan langsung tanpa potongan platform: `Margin Kontribusi = Harga Jual per Unit - HPP per Unit`. Pada marketplace, gunakan `net_profit` per unit sebagai margin kontribusi riil.
- Rumus BEP dalam Satuan Unit:
  `BEP (Unit) = Total Biaya Tetap Bulanan / Margin Kontribusi per Unit`
- Rumus BEP dalam Satuan Rupiah (Omzet Minimal):
  `BEP (Rupiah) = BEP (Unit) x Harga Jual per Unit`

Jika penjualan berada di bawah angka BEP unit, bisnis mengalami kerugian operasional. Jika penjualan di atas BEP unit, bisnis mulai menghasilkan laba bersih riil.

## Strategi Pemasaran Digital Dasar bagi UMKM
Langkah praktis memperluas jangkauan pasar bagi UMKM dengan anggaran minim:
1. Pendaftaran Google Business Profile (Google Bisnisku): Membantu toko fisik atau dapur produksi muncul di Google Maps dan pencarian lokal saat calon konsumen mencari produk terdekat.
2. WhatsApp Business & Katalog Produk: Menyediakan nomor kontak resmi yang memiliki fitur pesan balasan otomatis, jam buka toko, serta etalase katalog produk beserta foto dan harga jelas.
3. Optimasi Konten Media Sosial Berbasis Cerita (*Storytelling*): Membagikan proses di balik layar (*behind the scenes*), kebersihan dapur, pemilihan bahan baku segar, dan testimoni jujur pelanggan di TikTok, Instagram Reels, atau Facebook.
4. Program Loyalitas Sederhana: Memberikan kupon diskon untuk pembelian berulang (misal: beli 9 gratis 1 cup) guna meningkatkan *customer retention rate*.
