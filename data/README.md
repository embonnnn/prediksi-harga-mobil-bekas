# Kamus Data (Data Dictionary)

Dataset ini berisi data spesifikasi dan harga jual kendaraan bekas (studi kasus dataset Cardekho) yang digunakan untuk membangun model prediksi harga wajar (estimasi harga jual).

- **Nama File:** `DATASET TERBARU MOBIL BEKAS.csv`
- **Format / Delimiter:** CSV dipisahkan titik koma (`;`)
- **Ukuran Data:** 549 baris × 8 kolom (0 *missing value*, 15 baris duplikat; 534 baris bersih setelah deduplikasi)
- **Target Prediksi:** `selling_price`

| Nama Kolom | Tipe Data | Arti / Deskripsi | Satuan / Contoh Nilai |
| :--- | :--- | :--- | :--- |
| `name` | Teks (`object`) | Merek, seri, dan varian mobil (394 nilai unik) | Contoh: `Maruti 800 AC`, `Hyundai Verna 1.6 SX` |
| `year` | Angka (`int64`) | Tahun produksi mobil | Tahun (rentang: 1996 – 2020) |
| `selling_price` | Angka (`int64`) | Harga jual mobil bekas *(target prediksi)* | Rupee India / INR (40.000 – 8.150.000) |
| `km_driven` | Angka (`int64`) | Total jarak tempuh pemakaian mobil | Kilometer / km (1.136 – 560.000) |
| `fuel` | Kategori (`object`) | Jenis bahan bakar kendaraan | `Petrol`, `Diesel`, `CNG`, `LPG` |
| `seller_type` | Kategori (`object`) | Jenis penjual kendaraan | `Individual`, `Dealer`, `Trustmark Dealer` |
| `transmission` | Kategori (`object`) | Jenis sistem transmisi | `Manual`, `Automatic` |
| `owner` | Kategori (`object`) | Riwayat urutan kepemilikan mobil | `First Owner`, `Second Owner`, `Third Owner`, `Fourth & Above Owner` |
