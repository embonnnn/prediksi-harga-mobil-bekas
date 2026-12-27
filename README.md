# Prediksi Harga Wajar Mobil Bekas (Used Car Price Prediction)

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Status-Live-success)

> **Demo Interaktif:** [Kalkulator Estimasi Harga Mobil Bekas (Streamlit)](https://prediksi-harga-mobil-bekas-diisrpzl8rhdt57jau7m9z.streamlit.app)

Mini Project Sains Data (W152500014) — **Kelompok 4**, Universitas Mercu Buana (Kurikulum 2025).

## 1. Business Problem
Pasar jual-beli mobil bekas sering mengalami ketidakpastian harga karena banyaknya faktor yang memengaruhi nilai jual, seperti merek, tahun produksi, jarak tempuh, jenis bahan bakar, transmisi, dan riwayat kepemilikan. Proyek ini membangun model *machine learning* regresi beserta kalkulator web interaktif untuk memberikan **estimasi harga wajar** secara objektif agar pembeli dan penjual memiliki acuan negosiasi yang lebih akurat.

## 2. Key Results
Model dievaluasi menggunakan dataset kendaraan bekas (`DATASET TERBARU MOBIL BEKAS.csv`, **549 baris awal / 534 baris bersih × 8 kolom**) dengan pembagian data latih dan uji 80:20.

| Model | MAE (INR) | RMSE (INR) | R² Score | Catatan |
| :--- | :---: | :---: | :---: | :--- |
| Linear Regression (Baseline) | 196.703,09 | 576.426,19 | 0,5526 | *Baseline* perbandingan |
| **Random Forest Regressor** | **208.859,40** | **524.904,52** | **0,6290** | **Model terpilih (terbaik di RMSE & R²)** |

**Dampak & Insight Bisnis:**
- Random Forest meningkatkan kemampuan menjelaskan variasi harga dari **55,26%** menjadi **62,90%** (+7,64%) dan menekan kesalahan prediksi ekstrem (RMSE turun **51.521,67 INR** dibanding baseline).
- Estimasi sebaiknya ditampilkan dalam rentang harga wajar (**±MAE**) sebagai ruang negosiasi realistis.
- Pada segmen mobil *ultra-luxury* (contoh: Mercedes-Benz S-Class S 350d), model cenderung *underpredict* karena kelangkaan data di kelas harga tinggi dan belum adanya fitur kapasitas mesin (CC) / varian kelas mobil.

## 3. Repository Structure
```text
prediksi-harga-mobil-bekas/
├── data/
│   ├── DATASET TERBARU MOBIL BEKAS.csv
│   └── README.md                         # Kamus data (data dictionary)
├── notebook/
│   └── Kelompok4_Prediksi_Harga_Mobil_Bekas.ipynb
├── dashboard/
│   ├── app.py                            # Aplikasi Streamlit (Kalkulator & EDA)
│   └── model_harga_mobil.joblib
├── report/
│   └── Laporan_Artikel_Ilmiah.pdf        # Laporan 10–15 halaman (APA)
├── slides/
│   └── Pitch_Deck_Kelompok4.pdf          # Slide presentasi (8–12 slide)
├── requirements.txt
└── README.md
