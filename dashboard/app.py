import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Estimasi Harga Mobil Bekas - Kelompok 4",
    page_icon="🚗",
    layout="wide",
)


@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/embonnnn/prediksi-harga-mobil-bekas/main/data/DATASET%20TERBARU%20MOBIL%20BEKAS.csv"
    df = pd.read_csv(url, sep=";").drop_duplicates().copy()
    df["brand"] = df["name"].str.split().str[0]
    df["car_age"] = df["year"].max() - df["year"]
    return df


@st.cache_resource
def train_model(df):
    fitur_numerik = ["year", "car_age", "km_driven"]
    fitur_kategori = ["brand", "fuel", "seller_type", "transmission", "owner"]
    X = df[fitur_numerik + fitur_kategori]
    y = df["selling_price"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), fitur_numerik),
            ("cat", OneHotEncoder(handle_unknown="ignore"), fitur_kategori),
        ]
    )
    pipe = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(n_estimators=200, random_state=42)),
        ]
    )
    pipe.fit(X, y)
    return pipe


try:
    df = load_data()
    model = train_model(df)
except Exception as e:
    st.error(f"Gagal memuat dataset atau melatih model: {e}")
    st.stop()

# --- HEADER ---
st.title("🚗 Kalkulator Estimasi Harga Wajar Mobil Bekas")
st.caption(
    "Mini Project Sains Data — Kelompok 4 (Universitas Mercu Buana) | Model: Random Forest Regressor"
)

# --- SIDEBAR INPUT (KALKULATOR) ---
st.sidebar.header("Masukkan Spesifikasi Mobil")

brands = sorted(df["brand"].unique().tolist())
fuels = sorted(df["fuel"].unique().tolist())
seller_types = sorted(df["seller_type"].unique().tolist())
transmissions = sorted(df["transmission"].unique().tolist())
owners = sorted(df["owner"].unique().tolist())

brand = st.sidebar.selectbox(
    "Merek (Brand)", brands, index=brands.index("Maruti") if "Maruti" in brands else 0
)
year = st.sidebar.slider(
    "Tahun Produksi", int(df["year"].min()), int(df["year"].max()), 2016
)
km_driven = st.sidebar.number_input(
    "Jarak Tempuh (km)", min_value=0, max_value=600000, value=45000, step=5000
)
fuel = st.sidebar.selectbox("Bahan Bakar", fuels)
seller_type = st.sidebar.selectbox("Jenis Penjual", seller_types)
transmission = st.sidebar.selectbox("Transmisi", transmissions)
owner = st.sidebar.selectbox("Riwayat Kepemilikan", owners)

car_age = int(df["year"].max()) - year

if st.sidebar.button("Hitung Estimasi Harga", type="primary", use_container_width=True):
    input_df = pd.DataFrame(
        [
            {
                "year": year,
                "car_age": car_age,
                "km_driven": km_driven,
                "brand": brand,
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner,
            }
        ]
    )
    pred_price = float(model.predict(input_df)[0])
    mae_margin = 208859.40  # MAE Random Forest pada data uji

    st.success("### Hasil Estimasi Harga Wajar")
    col1, col2, col3 = st.columns(3)
    col1.metric("Estimasi Harga", f"INR {pred_price:,.0f}")
    col2.metric("Batas Bawah (±MAE)", f"INR {max(0, pred_price - mae_margin):,.0f}")
    col3.metric("Batas Atas (±MAE)", f"INR {pred_price + mae_margin:,.0f}")
    st.info(
        f"Profil input: **{brand} ({year}, umur {car_age} tahun)** | "
        f"{km_driven:,} km | {fuel} | {transmission} | {owner}"
    )

st.divider()

# --- VISUALISASI EDA (3 GRAFIK) ---
st.subheader("Visualisasi Data Mobil Bekas (EDA)")
g1, g2, g3 = st.columns(3)

with g1:
    st.markdown("**1. Distribusi Harga Jual**")
    fig1, ax1 = plt.subplots(figsize=(5, 3.8))
    sns.histplot(df["selling_price"], bins=25, kde=True, color="steelblue", ax=ax1)
    ax1.set_xlabel("Harga Jual (INR)")
    ax1.set_ylabel("Jumlah Mobil")
    plt.tight_layout()
    st.pyplot(fig1)

with g2:
    st.markdown("**2. Harga Berdasarkan Transmisi**")
    fig2, ax2 = plt.subplots(figsize=(5, 3.8))
    sns.boxplot(x="transmission", y="selling_price", data=df, palette="Set2", ax=ax2)
    ax2.set_xlabel("Transmisi")
    ax2.set_ylabel("Harga Jual (INR)")
    plt.tight_layout()
    st.pyplot(fig2)

with g3:
    st.markdown("**3. Hubungan Tahun vs Harga Jual**")
    fig3, ax3 = plt.subplots(figsize=(5, 3.8))
    sns.scatterplot(
        x="year", y="selling_price", hue="transmission", data=df, alpha=0.7, ax=ax3
    )
    ax3.set_xlabel("Tahun Produksi")
    ax3.set_ylabel("Harga Jual (INR)")
    plt.tight_layout()
    st.pyplot(fig3)

st.divider()

# --- RINGKASAN MODEL & REKOMENDASI BISNIS ---
c_left, c_right = st.columns(2)

with c_left:
    st.subheader("Perbandingan Kinerja Model")
    metrics_df = pd.DataFrame(
        [
            {"Model": "Linear Regression (Baseline)", "MAE (INR)": "196,703.09", "RMSE (INR)": "576,426.19", "R²": 0.5526},
            {"Model": "Random Forest Regressor", "MAE (INR)": "208,859.40", "RMSE (INR)": "524,904.52", "R²": 0.6290},
        ]
    )
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

with c_right:
    st.subheader("Rekomendasi Bisnis")
    st.markdown(
        """
        - **Gunakan Rentang Harga (±MAE):** Estimasi harga sebaiknya ditampilkan dalam bentuk kisaran wajar agar pembeli dan penjual punya ruang negosiasi realistis.
        - **Waspadai Outlier Mobil Mewah:** Pada segmen *ultra-luxury* (seperti Mercedes-Benz S-Class), model masih cenderung *underpredict* karena keterbatasan data historis di kelas tersebut.
        - **Pengembangan Lanjutan:** Tambahkan fitur kapasitas mesin (CC) dan varian/kelas mobil, serta perbesar dataset untuk meningkatkan akurasi estimasi.
        """
    )
