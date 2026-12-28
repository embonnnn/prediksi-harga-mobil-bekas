from __future__ import annotations

import html
import textwrap
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# =============================================================================
# 1. KONSTANTA, TEMA & HELPER FORMAT
# =============================================================================
ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
LOGO_PATH = STATIC_DIR / "logo.svg"
ICON_PATH = STATIC_DIR / "icon.svg"
DATA_PATH = ROOT / "data" / "DATASET TERBARU MOBIL BEKAS.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/embonnnn/prediksi-harga-mobil-bekas/main/"
    "data/DATASET%20TERBARU%20MOBIL%20BEKAS.csv"
)
FEEDBACK_URL = "https://github.com/embonnnn/prediksi-harga-mobil-bekas/issues/new"

NUM_FEATURES = ["year", "car_age", "km_driven"]
CAT_FEATURES = ["brand", "fuel", "seller_type", "transmission", "owner"]

FEATURE_LABELS = {
    "year": "Tahun produksi",
    "car_age": "Umur mobil",
    "km_driven": "Jarak tempuh",
    "brand": "Merek",
    "fuel": "Bahan bakar",
    "seller_type": "Jenis penjual",
    "transmission": "Transmisi",
    "owner": "Riwayat pemilik",
}

PRICE_BINS = [0, 200_000, 500_000, 1_000_000, np.inf]
PRICE_LABELS = ["< ₹200 rb", "₹200–500 rb", "₹500 rb–1 jt", "> ₹1 jt"]
LOG_PRICE_TICKS = [50_000, 100_000, 200_000, 500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000]
PLOT_CONFIG = {"displayModeBar": False, "responsive": True}

# Tema TIDAK dideteksi dari Python (st.context.theme bisa kosong saat pindah halaman).
# Sebagai gantinya:
# - HTML kustom memakai token CSS `light-dark()` yang mengikuti `color-scheme` milik
#   Streamlit pada .stApp (lihat TOKENS_CSS);
# - grafik memakai tema native Streamlit (theme="streamlit") untuk font, grid, tooltip,
#   dan colorway. Warna trace di bawah ini sengaja netral-tema: terbaca di latar terang
#   maupun gelap (indigo transparan menyatu otomatis dengan warna kartu).
PLOT_COLORWAY = ["#6360E6", "#12A08C", "#E25C14", "#D94A9C", "#1F8AE8", "#BE7F00", "#9462DE", "#E54B4B"]
PLOT_MUTED_BAR = "rgba(110, 106, 232, 0.28)"
PLOT_TEAL = "#12A08C"
PLOT_ORANGE = "#E2590F"
PLOT_RED = "#E5484D"
PLOT_REF = "rgba(128, 130, 152, 0.95)"
# Skala divergen dengan luminans setara (merah – slate – indigo) agar teks putih
# terbaca (kontras > 4,8:1) di semua sel, baik pada tema terang maupun gelap.
HEAT_COLORSCALE = [
    [0.0, "#C63C45"],
    [0.5, "#6C6F86"],
    [1.0, "#5A5AD4"],
]

st.set_page_config(
    page_title="AutoValue | Harga Mobil Bekas",
    page_icon=str(ICON_PATH) if ICON_PATH.exists() else ":material/directions_car:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def dec_id(value: float, digits: int = 2) -> str:
    """Format angka desimal gaya Indonesia: 0.629 -> '0,629'."""
    text = f"{value:,.{digits}f}"
    return text.replace(",", "_").replace(".", ",").replace("_", ".")


def inr(value: float) -> str:
    """Format rupee India dengan pemisah ribuan titik: 208659 -> '₹ 208.659'."""
    value = float(value)
    sign = "-" if value < 0 else ""
    return f"{sign}₹ {abs(value):,.0f}".replace(",", ".")


def signed_inr(value: float) -> str:
    """Seperti inr(), tetapi nilai positif diberi tanda '+' agar arah delta jelas."""
    return ("+" if value > 0 else "") + inr(value)


def signed_num(value: float, suffix: str = "") -> str:
    return ("+" if value > 0 else "") + f"{value:,.0f}".replace(",", ".") + suffix


def inr_short(value: float) -> str:
    """Format singkat untuk sumbu grafik: 500000 -> '₹500 rb', 2250000 -> '₹2,3 jt'."""
    value = float(value)
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= 1_000_000:
        text = f"{value / 1_000_000:.1f}".rstrip("0").rstrip(".")
        return f"{sign}₹{text.replace('.', ',')} jt"
    if value >= 1_000:
        return f"{sign}₹{value / 1_000:.0f} rb"
    return f"{sign}₹{value:.0f}"


def nice_step(raw: float) -> float:
    if raw <= 0:
        return 1.0
    magnitude = 10 ** np.floor(np.log10(raw))
    for multiplier in (1, 2, 2.5, 5, 10):
        if raw <= multiplier * magnitude:
            return float(multiplier * magnitude)
    return float(10 * magnitude)


def nice_ticks(vmax: float, target: int = 4) -> list[float]:
    step = nice_step(vmax / target) if vmax > 0 else 1.0
    return [float(t) for t in np.arange(0, vmax + step * 0.5, step)]


def signed_price_ticks(vmin: float, vmax: float, target: int = 5) -> tuple[list[float], list[str]]:
    step = nice_step((vmax - vmin) / target) if vmax > vmin else 1.0
    start = np.floor(vmin / step) * step
    ticks = [float(t) for t in np.arange(start, vmax + step * 0.6, step)]
    labels = [("-" if t < 0 else "") + inr_short(abs(t)) for t in ticks]
    return ticks, labels


def base_layout(fig: go.Figure, height: int = 360, legend: bool = False, margin: dict | None = None) -> None:
    """Layout dasar grafik: latar transparan; font, grid, dan tooltip diatur tema Streamlit."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=6, r=6, t=8, b=6) if margin is None else margin,
        colorway=PLOT_COLORWAY,
        showlegend=legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        barcornerradius=4,
        dragmode=False,
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)


def set_price_ticks(
    fig: go.Figure, axis: str, vmax: float, log: bool = False, pad: float = 1.06, tick_step: int = 1
) -> None:
    """Pasang tick harga bergaya Indonesia pada sumbu x/y (grid mengikuti tema Streamlit)."""
    if log:
        ticks = [t for t in LOG_PRICE_TICKS[:: max(1, tick_step)] if t <= vmax * 1.35]
        kwargs = dict(tickvals=ticks, ticktext=[inr_short(t) for t in ticks])
    else:
        ticks = [t for t in nice_ticks(vmax) if t <= vmax * 1.35]
        kwargs = dict(
            tickvals=ticks,
            ticktext=[inr_short(t) for t in ticks],
            range=[0, max(vmax * pad, 1)],
        )
    (fig.update_xaxes if axis == "x" else fig.update_yaxes)(**kwargs)


# =============================================================================
# 2. DATA & MODEL (di-cache supaya tidak dilatih ulang tiap kali klik)
# =============================================================================
@st.cache_data(show_spinner=False)
def load_data() -> tuple[pd.DataFrame, int]:
    """Baca dataset, buang duplikat, dan tambahkan kolom turunan brand & car_age."""
    if DATA_PATH.exists():
        raw = pd.read_csv(DATA_PATH, sep=";")
    else:
        raw = pd.read_csv(DATA_URL, sep=";")
    n_raw = len(raw)
    df = raw.drop_duplicates().copy()
    df["brand"] = df["name"].str.split().str[0]
    df["car_age"] = int(df["year"].max()) - df["year"]
    return df, n_raw


def build_pipeline(model) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ]
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def _scores(y_true, y_pred) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


@st.cache_resource(show_spinner="Menyiapkan model dan menghitung evaluasi...")
def train_models() -> dict:
    """Latih LR & RF pada split yang sama dengan notebook (80:20, random_state=42)."""
    df, _ = load_data()
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df["selling_price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = build_pipeline(RandomForestRegressor(n_estimators=200, random_state=42))
    lr = build_pipeline(LinearRegression())
    rf.fit(X_train, y_train)
    lr.fit(X_train, y_train)

    pred_rf = rf.predict(X_test)
    pred_lr = lr.predict(X_test)
    metrics = {"rf": _scores(y_test, pred_rf), "lr": _scores(y_test, pred_lr)}

    test_df = df.loc[X_test.index].copy()
    test_df["pred_rf"] = pred_rf
    test_df["pred_lr"] = pred_lr
    test_df["residual"] = test_df["pred_rf"] - test_df["selling_price"]
    test_df["abs_error"] = test_df["residual"].abs()
    test_df["bucket"] = pd.cut(
        test_df["selling_price"], bins=PRICE_BINS, labels=PRICE_LABELS, right=False
    )

    bucket_stats = (
        test_df.groupby("bucket", observed=False)
        .agg(
            Jumlah=("selling_price", "size"),
            MAE=("abs_error", "mean"),
            RMSE=("residual", lambda s: float(np.sqrt(np.mean(np.square(s))))),
            Median=("selling_price", "median"),
        )
        .reset_index()
    )

    # Feature importance: gabungkan one-hot encoding kembali ke fitur aslinya
    names = rf.named_steps["preprocessor"].get_feature_names_out()
    importances = rf.named_steps["model"].feature_importances_
    fi_detail = pd.DataFrame({"feature": names, "importance": importances})

    def _source_feature(encoded_name: str) -> str:
        raw_name = encoded_name.split("__", 1)[1]
        for cat in CAT_FEATURES:
            if raw_name.startswith(cat + "_"):
                return cat
        return raw_name

    fi_detail["Fitur"] = fi_detail["feature"].map(_source_feature)
    fi_group = (
        fi_detail.groupby("Fitur", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
    )
    fi_group["Label"] = fi_group["Fitur"].map(FEATURE_LABELS)

    return {
        "rf": rf,
        "lr": lr,
        "metrics": metrics,
        "test_df": test_df,
        "bucket_stats": bucket_stats,
        "fi_group": fi_group,
        "fi_detail": fi_detail,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "train_km_max": int(X_train["km_driven"].max()),
    }


# =============================================================================
# 3. GAYA VISUAL (CSS) & KOMPONEN TAMPILAN
# =============================================================================
TOKENS_CSS = """
<style>
/* Token warna halaman (fallback terang untuk browser lama). */
.stApp {
  --bg: #FFFFFF;
  --sidebar: #FAFAFC;
  --card: #FFFFFF;
  --panel: #F6F6FA;
  --panel-border: #E9E9F1;
  --border: #E4E4EC;
  --text: #14151C;
  --muted: #5A5B6B;
  --faint: #7A7B8C;
  --accent: #5B5BD6;
  --accent-soft: #EEF0FF;
  --range-track: #E9E9F1;
}
/* Browser modern: token mengikuti `color-scheme` yang dipasang Streamlit pada .stApp,
   sehingga otomatis sama dengan tema aktif (Light/Dark/System) di menu ⋮. */
@supports (color: light-dark(#FFFFFF, #0B0C11)) {
  .stApp {
    --bg: light-dark(#FFFFFF, #0B0C11);
    --sidebar: light-dark(#FAFAFC, #0F1016);
    --card: light-dark(#FFFFFF, #101219);
    --panel: light-dark(#F6F6FA, #151722);
    --panel-border: light-dark(#E9E9F1, #222432);
    --border: light-dark(#E4E4EC, #262833);
    --text: light-dark(#14151C, #E9E9F1);
    --muted: light-dark(#5A5B6B, #A4A5B8);
    --faint: light-dark(#7A7B8C, #808298);
    --accent: light-dark(#5B5BD6, #5E5CE6);
    --accent-soft: light-dark(#EEF0FF, #171833);
    --range-track: light-dark(#E9E9F1, #262833);
  }
}
</style>
"""

CSS_BODY = """
<style>
/* ---------- Dasar ---------- */
html, body, .stApp { font-family: 'Geist', 'Segoe UI', system-ui, -apple-system, sans-serif; }
.stApp { background: var(--bg); color: var(--text); }
.block-container { max-width: 1440px; }
/* Rapatkan jarak kosong di atas judul agar konten tidak terlalu turun (semua halaman). */
[data-testid="stMainBlockContainer"] { padding-top: 1.5rem !important; }
/* Area gulir utama selalu menyisakan ruang scrollbar agar konten tidak bergeser
   horizontal saat berpindah antara halaman yang panjang dan yang pendek. */
[data-testid="stMain"] { scrollbar-gutter: stable; }
code, pre, kbd { font-family: 'Geist Mono', 'Cascadia Mono', Consolas, monospace; }

/* Header Streamlit: hanya menu ⋮ yang dipertahankan (berisi pemilih tema) */
[data-testid="stHeader"] { background: var(--bg); }
[data-testid="stDecoration"], [data-testid="stAppDeployButton"], [data-testid="stToolbarActions"] { display: none !important; }
[data-testid="stMainMenu"] button { color: var(--muted); }
[data-testid="stMainMenu"] button:hover { background: var(--panel); color: var(--text); }
[data-testid="stExpandSidebarButton"] {
  background: var(--card); border: 1px solid var(--border); border-radius: 8px; box-shadow: none;
}
[data-testid="stExpandSidebarButton"]:hover { background: var(--panel); border-color: var(--border); }
[data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"] { color: var(--muted) !important; }

/* Tautan aksi di bilah atas, tepat di samping menu Streamlit (⋮). */
[data-testid="stElementContainer"]:has(.topbar-action-wrap) {
  position: fixed !important;
  top: 14px !important;
  right: 48px !important;
  z-index: 999991;
  margin: 0 !important;
  padding: 0 !important;
  height: auto !important;
  width: auto !important;
}
.topbar-action {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  height: 25px;
  padding: 0 0.6rem;
  border: 1px solid var(--border);
  border-radius: 7px;
  background: var(--card);
  color: var(--muted) !important;
  font-size: 0.78rem;
  font-weight: 550;
  line-height: 1;
  white-space: nowrap;
  text-decoration: none !important;
  transition: background-color 0.15s ease, color 0.15s ease;
}
.topbar-action:hover { background: var(--panel); color: var(--text) !important; }
.topbar-action:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.topbar-action svg { width: 14px; height: 14px; flex: 0 0 14px; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] { background: var(--sidebar); border-right: 1px solid var(--border); }
[data-testid="stSidebarHeader"] { padding-bottom: 0.25rem; }
.side-panel { margin-top: 14px; padding-top: 14px; border-top: 1px solid var(--border); }
.side-title { font-size: 0.68rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: var(--faint); margin-bottom: 6px; }
.side-row { display: flex; justify-content: space-between; gap: 10px; font-size: 0.79rem; color: var(--muted); padding: 3px 0; }
.side-row b { color: var(--text); font-weight: 550; font-variant-numeric: tabular-nums; text-align: right; }
.side-note { font-size: 0.74rem; line-height: 1.55; color: var(--muted); margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--border); }
.side-note b { color: var(--text); font-weight: 550; }

/* ---------- Judul halaman & toolbar ---------- */
/* Deskripsi halaman lebih dekat ke judul dan tidak menempel ke kartu di bawahnya. */
[data-testid="stHeading"] h1 { padding-bottom: 0.25rem !important; }
.page-desc { color: var(--muted); font-size: 0.9rem; line-height: 1.55; margin: 0 0 0.9rem; max-width: 780px; }
.page-desc b { color: var(--text); font-weight: 600; }
.page-desc code { font-size: 0.8em; background: var(--panel); border: 1px solid var(--border); border-radius: 4px; padding: 1px 5px; color: var(--text); }
/* Popover & dialog dirender di portal luar .stApp: pakai warna teks native + opacity. */
.filter-title { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: inherit; opacity: 0.65; margin-bottom: 2px; }

/* ---------- Kartu (st.container(border=True)) & KPI (st.metric border=True) ---------- */
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"][data-test-wrap="false"] {
  background: var(--card);
  border-color: var(--border) !important;
  border-radius: 10px !important;
}
/* Padding kartu seragam & lega agar teks tidak menempel ke garis tepi. */
[data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"][data-test-wrap="false"] {
  padding: 1.25rem 1.4rem !important;
}
/* Kartu-kartu dalam satu baris dibuat sama tinggi agar sisi bawahnya sejajar. */
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] { height: 100%; }
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(
    > [data-testid="stVerticalBlock"][data-test-wrap="false"]
  ) {
  display: flex;
  flex-direction: column;
  flex: 1 1 auto;
}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"][data-test-wrap="false"] {
  flex: 1 1 auto;
}
/* KPI (st.metric border=True): kartu pendek tanpa delta ikut meregang setinggi kartu lain. */
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(
    > [data-testid="stMetric"]
  ) {
  display: flex;
  flex-direction: column;
  flex: 1 1 auto;
}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stMetric"] {
  flex: 1 1 auto;
}
[data-testid="stMetric"] > div { padding: 1rem 1.35rem 1.05rem !important; }
/* Header kartu: kolom menu ⋮ berlebar tetap agar tombol selalu di pojok kanan kartu. */
[data-testid="stVerticalBlock"][data-test-wrap="false"] [data-testid="stHorizontalBlock"]:has(
    [data-testid="stMenuButtonButton"]
  ) {
  gap: 0.5rem !important;
  flex-wrap: nowrap !important;
}
[data-testid="stVerticalBlock"][data-test-wrap="false"] [data-testid="stHorizontalBlock"]:has(
    [data-testid="stMenuButtonButton"]
  ) > [data-testid="stColumn"]:first-child {
  width: auto !important;
  flex: 1 1 auto !important;
  min-width: 0 !important;
}
[data-testid="stVerticalBlock"][data-test-wrap="false"] [data-testid="stHorizontalBlock"]:has(
    [data-testid="stMenuButtonButton"]
  ) > [data-testid="stColumn"]:last-child {
  width: 35px !important;
  flex: 0 0 35px !important;
  min-width: 35px !important;
  max-width: 35px !important;
}
/* Tautan "Buka Kalkulator" di baris unduh disamakan gayanya dengan tombol Unduh CSV. */
[data-testid="stHorizontalBlock"]:has([data-testid="stDownloadButton"]) a[data-testid="stPageLink-NavLink"] {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.5rem;
  box-sizing: border-box;
  width: 100%;
  min-height: 2.5rem;
  padding: 0.25rem 0.75rem;
  margin: 0;
  border: 1px solid var(--border);
  border-radius: 0.6rem;
  background-color: var(--card);
  color: var(--text) !important;
  font-size: 1rem;
  font-weight: 400;
  line-height: 1.6;
  text-transform: none;
  text-decoration: none;
  transition: all 0.2s ease;
}
[data-testid="stHorizontalBlock"]:has([data-testid="stDownloadButton"]) a[data-testid="stPageLink-NavLink"] p {
  margin: 0 !important;
  color: inherit !important;
  font-size: 1rem !important;
  font-weight: 400 !important;
  line-height: 1.6 !important;
}
[data-testid="stHorizontalBlock"]:has([data-testid="stDownloadButton"]) a[data-testid="stPageLink-NavLink"] [data-testid="stIconMaterial"] {
  color: inherit !important;
  font-size: 14px !important;
  width: 14px;
  height: 14px;
  line-height: 14px;
}
[data-testid="stHorizontalBlock"]:has([data-testid="stDownloadButton"]) a[data-testid="stPageLink-NavLink"]:hover {
  background-color: rgba(153, 153, 194, 0.15) !important;
}
[data-testid="stHorizontalBlock"]:has([data-testid="stDownloadButton"]) a[data-testid="stPageLink-NavLink"]:focus-visible {
  outline: none;
  box-shadow: 0 0 0 0.2rem rgba(91, 91, 214, 0.5);
}
[data-testid="stMetric"] {
  background: var(--card);
  border-color: var(--border) !important;
  border-radius: 10px !important;
}
[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stMetricValue"] { color: var(--text); letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
[data-testid="stMetricDelta"] { font-variant-numeric: tabular-nums; }

/* ---------- Isi kartu grafik ---------- */
.chart-title { font-size: 0.95rem; font-weight: 600; color: var(--text); letter-spacing: -0.005em; line-height: 1.35; margin: 0 0 2px; }
.chart-sub { font-size: 0.8rem; line-height: 1.48; color: var(--muted); margin: 0 0 6px; }
.chart-footnote { font-size: 0.76rem; line-height: 1.5; color: var(--faint); margin: 2px 0 0; }
.chart-footnote b { color: var(--text); font-weight: 550; }

/* ---------- Panel catatan & angka kecil ---------- */
.note-eyebrow { font-size: 0.68rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: var(--faint); margin-bottom: 6px; }
.note-title { font-size: 0.95rem; font-weight: 600; color: var(--text); margin: 0 0 8px; }
.analyst-note { border-left: 2px solid var(--accent); padding: 2px 0 2px 12px; margin: 12px 0 2px; color: var(--muted); font-size: 0.83rem; line-height: 1.58; }
.analyst-note b { color: var(--text); font-weight: 600; }
.analyst-list { margin: 0; padding-left: 1.05rem; color: var(--muted); font-size: 0.84rem; line-height: 1.58; }
.analyst-list li { margin-bottom: 6px; padding-left: 2px; }
.analyst-list li:last-child { margin-bottom: 0; }
.analyst-list b { color: var(--text); font-weight: 600; }

.stat-pair { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin: 8px 0 10px; }
.stat-box { background: var(--panel); border: 1px solid var(--panel-border); border-radius: 8px; padding: 11px 14px; }
.stat-num { font-size: 1.25rem; font-weight: 650; color: var(--text); line-height: 1.15; font-variant-numeric: tabular-nums; }
.stat-lab { font-size: 0.74rem; color: var(--muted); margin-top: 2px; }
.kv { display: flex; justify-content: space-between; gap: 12px; font-size: 0.82rem; padding: 7px 0; border-bottom: 1px solid var(--border); color: var(--muted); }
.kv b { color: var(--text); font-weight: 550; text-align: right; overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
.kv:last-of-type { border-bottom: none; }

/* ---------- Kalkulator ---------- */
.result-card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 20px 22px 18px; }
.result-label { font-size: 0.68rem; font-weight: 600; letter-spacing: 0.09em; text-transform: uppercase; color: var(--muted); }
.result-price { font-size: 2.35rem; font-weight: 650; letter-spacing: -0.025em; color: var(--text); line-height: 1.1; margin: 6px 0 12px; font-variant-numeric: tabular-nums; }
.result-sub { font-size: 0.78rem; color: var(--muted); }
.result-range { display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; font-size: 1.1rem; font-weight: 600; color: var(--text); margin-top: 2px; font-variant-numeric: tabular-nums; }
.result-range .dash { color: var(--faint); font-weight: 400; }
.range-track { position: relative; height: 8px; background: var(--range-track); border-radius: 99px; margin: 18px 0 8px; }
.range-band { position: absolute; top: 0; bottom: 0; background: var(--accent); opacity: 0.34; border-radius: 99px; min-width: 3px; }
.range-marker { position: absolute; top: 50%; width: 12px; height: 12px; background: var(--accent); border: 2px solid var(--panel); border-radius: 50%; transform: translate(-50%, -50%); }
.range-labels { display: flex; justify-content: space-between; gap: 10px; flex-wrap: wrap; font-size: 0.72rem; color: var(--muted); }
.result-foot { margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--border); font-size: 0.76rem; line-height: 1.5; color: var(--muted); }
.mini-text { font-size: 0.84rem; line-height: 1.55; color: var(--muted); }
.mini-text b { color: var(--text); font-weight: 600; }

/* ---------- Dialog / drawer (di portal luar .stApp: pakai warna teks native) ---------- */
.drawer-eyebrow { font-size: 0.68rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: inherit; opacity: 0.65; margin-bottom: 4px; }
.drawer-title { font-size: 1.1rem; font-weight: 600; color: inherit; margin-bottom: 8px; }
</style>
"""

st.markdown(TOKENS_CSS, unsafe_allow_html=True)
st.markdown(CSS_BODY, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Penjelasan grafik (dibuka dari menu ⋮ pada kartu grafik)
# -----------------------------------------------------------------------------
CHART_INFO: dict[str, tuple[str, str]] = {
    "hist_price": (
        "Distribusi harga jual",
        "Histogram mengelompokkan mobil ke dalam interval harga; tinggi batang menunjukkan **jumlah mobil** pada interval tersebut. "
        "Garis putus-putus menandai **median** (nilai tengah). Jika ekor kanan lebih panjang daripada kiri, sebaran miring ke kanan: "
        "sedikit mobil mewah menarik rata-rata ke atas.\n\n"
        "Aktifkan **skala logaritmik** lewat menu ⋮ bila harga rendah sulit terlihat karena rentang harganya sangat lebar.",
    ),
    "box_price": (
        "Harga per kelompok (boxplot)",
        "Setiap kotak merangkum sebaran harga satu kelompok. Garis di dalam kotak = **median**; kotak = 50% data tengah (Q1–Q3); "
        "ujung garis (whisker) = batas data yang bukan outlier; titik di luar whisker = **outlier** menurut aturan 1,5 × IQR.\n\n"
        "Kotak yang lebih tinggi menunjukkan harga yang umumnya lebih mahal, sedangkan kotak yang lebih panjang menunjukkan harga yang lebih bervariasi. "
        "Skala logaritmik membantu melihat sebaran kelompok berharga rendah tanpa menghilangkan kelompok berharga tinggi.",
    ),
    "scatter_year": (
        "Harga vs tahun produksi",
        "Setiap titik adalah **satu mobil**: sumbu x = tahun produksi, sumbu y = harga jual, warna = jenis transmisi. "
        "Garis putus-putus adalah tren linear sederhana yang ditarik dari titik-titik pada data terfilter.\n\n"
        "Arah tren menunjukkan hubungan umum: tren naik berarti mobil yang lebih baru cenderung lebih mahal. "
        "Titik yang jauh dari garis adalah mobil yang harganya tidak biasa untuk tahunnya. Korelasi bukan berarti sebab-akibat.",
    ),
    "outlier": (
        "Outlier harga (metode IQR)",
        "IQR = Q3 − Q1, yaitu lebar 50% data tengah. Harga dianggap **outlier** bila berada di atas Q3 + 1,5 × IQR. "
        "Outlier tidak dibuang karena mobil mewah adalah bagian sah dari pasar — justru segmen inilah yang paling sulit diprediksi model.\n\n"
        "Lihat halaman **Aktual vs Prediksi** untuk melihat galat terbesar yang memang terkonsentrasi di segmen harga tinggi.",
    ),
    "feat_imp": (
        "Faktor paling berpengaruh",
        "Feature importance Random Forest menunjukkan **kontribusi relatif** tiap fitur dalam menurunkan galat prediksi; total seluruh fitur = 100%. "
        "Fitur kategori (merek, transmisi, bahan bakar, dll.) digabung kembali dari one-hot encoding ke fitur aslinya.\n\n"
        "Nilai ini berasal dari model yang dilatih pada **seluruh data latih**, sehingga tidak berubah ketika filter diubah. "
        "Penting: importance bukan sebab-akibat dan tidak menunjukkan arah pengaruh.",
    ),
    "corr_heat": (
        "Korelasi fitur numerik",
        "Korelasi Pearson (r) mengukur kekuatan hubungan **linear** antara dua fitur numerik: −1 (berlawanan arah sempurna) sampai +1 (searah sempurna); "
        "0 berarti tidak ada hubungan linear.\n\n"
        "Korelasi hanya menangkap hubungan linear dan bukan sebab-akibat. Karena umur mobil = tahun termuda − tahun produksi, "
        "korelasinya dengan tahun produksi selalu −1 (cermin). Warna dan angka dihitung dari data yang sedang terfilter.",
    ),
    "brand_median": (
        "Median harga per merek",
        "Setiap batang adalah **median** harga jual merek tersebut; hanya merek dengan minimal 5 mobil yang ditampilkan. "
        "Median dipakai agar tidak mudah tertarik oleh satu mobil yang sangat mahal.\n\n"
        "Perhatikan jumlah mobil (n) di label: median dari 5 mobil jauh lebih tidak pasti daripada median dari 100 mobil. "
        "Merek dengan n kecil perlu dibaca hati-hati.",
    ),
    "cat_median": (
        "Median harga per kelompok",
        "Grafik membandingkan **median harga** antar kategori pada fitur yang dipilih. Label (n=…) menunjukkan jumlah mobil di kelompok itu.\n\n"
        "Kelompok dengan n kecil perlu dibaca hati-hati karena satu-dua mobil bisa menggeser median. "
        "Gunakan pemilih di atas grafik untuk mengganti kategori.",
    ),
    "compare": (
        "Perbandingan kinerja model",
        "**MAE** = rata-rata selisih absolut antara prediksi dan harga aktual (semakin kecil semakin baik). "
        "**RMSE** = akar rata-rata kuadrat selisih; memberi hukuman lebih besar pada galat besar. "
        "**R²** = porsi variasi harga yang dapat dijelaskan model (makin mendekati 1 makin baik).\n\n"
        "Random Forest dipilih karena RMSE lebih rendah dan R² lebih tinggi. Namun Linear Regression sedikit lebih unggul di MAE, "
        "jadi Random Forest unggul pada kesalahan besar, bukan pada rata-rata kesalahan kecil.",
    ),
    "actual_vs_pred": (
        "Aktual vs prediksi (Random Forest)",
        "Sumbu x = harga aktual, sumbu y = harga prediksi. Garis putus-putus adalah **garis prediksi sempurna** (y = x): "
        "titik yang menempel di garis berarti prediksinya tepat.\n\n"
        "Titik **di bawah** garis = model memprediksi terlalu rendah (*underpredict*); titik **di atas** garis = terlalu tinggi (*overpredict*). "
        "Warna menunjukkan rentang harga aktual. Aktifkan skala logaritmik lewat menu ⋮ untuk memisahkan titik pada harga rendah.",
    ),
    "residual": (
        "Distribusi residual",
        "Residual = prediksi − harga aktual. Nilai 0 berarti prediksi tepat; nilai positif berarti model terlalu tinggi (*overpredict*), "
        "nilai negatif berarti terlalu rendah (*underpredict*).\n\n"
        "Sebaran yang rapat dan seimbang di sekitar nol menandakan prediksi tidak bias. Residual yang sangat ekstrem menunjukkan kasus "
        "yang perlu diperiksa — biasanya mobil mewah dengan harga jauh di atas kelompoknya.",
    ),
    "bucket_mae": (
        "Galat per rentang harga",
        "MAE per rentang harga dihitung dari data uji berdasarkan **harga aktual**. MAE = rata-rata selisih absolut antara prediksi dan harga aktual, "
        "dalam rupiah. Batang merah menandai rentang dengan galat terbesar.\n\n"
        "Rentang termahal hanya berisi sedikit mobil, sehingga MAE-nya bisa jauh di atas rata-rata keseluruhan. "
        "Inilah alasan model perlu dibaca sebagai **rentang estimasi**, bukan angka pasti.",
    ),
    "errors": (
        "5 galat prediksi terbesar",
        "Tabel menampilkan 5 mobil uji dengan selisih absolut terbesar antara prediksi Random Forest dan harga aktual. "
        "Baris-baris ini berguna untuk menganalisis kegagalan model (*error analysis*): biasanya berasal dari segmen mobil mewah "
        "dengan jumlah data yang sedikit dan fitur seperti kapasitas mesin yang belum tersedia.",
    ),
}


@st.dialog("Apa arti grafik ini?", position="right", width=420, icon=":material/info:")
def info_drawer(topic: str) -> None:
    title, body = CHART_INFO[topic]
    st.markdown(
        f'<div class="drawer-eyebrow">Panduan membaca</div><div class="drawer-title">{html.escape(title)}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(body)


def chart_head(title: str, subtitle: str = "") -> None:
    sub = f'<div class="chart-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="chart-title">{title}</div>{sub}', unsafe_allow_html=True)


def chart_menu(key: str, log_key: str | None = None, info_key: str | None = None) -> bool:
    """Menu ⋮ pada kartu grafik: toggle skala log dan/atau buka penjelasan grafik."""
    options: list[str] = []
    if log_key:
        options.append("log")
    if info_key:
        options.append("info")
    if not options:
        return False

    def _label(option: str) -> str:
        if option == "log":
            active = bool(st.session_state.get(log_key, False))
            return "Skala logaritmik: aktif" if active else "Skala logaritmik: nonaktif"
        return "Apa arti grafik ini?"

    chosen = st.menu_button(
        ":material/more_vert:",
        options,
        key=f"chart_menu_{key}",
        format_func=_label,
        help="Opsi grafik",
    )
    if chosen == "log" and log_key:
        st.session_state[log_key] = not bool(st.session_state.get(log_key, False))
        # Menu sudah dirender sebelum nilainya diproses; rerun agar label menu
        # ("aktif"/"nonaktif") dan grafik langsung sinkron pada tampilan berikutnya.
        st.rerun()
    elif chosen == "info" and info_key:
        info_drawer(info_key)
    return bool(st.session_state.get(log_key, False)) if log_key else False


@contextmanager
def chart_card(
    key: str,
    title: str,
    subtitle: str = "",
    *,
    log_key: str | None = None,
    info_key: str | None = None,
) -> Iterator[bool]:
    """Kartu grafik dengan judul di kiri dan menu ⋮ di kanan atas."""
    with st.container(border=True):
        if log_key or info_key:
            head_l, head_r = st.columns([1, 0.12], vertical_alignment="top", gap="small")
            with head_l:
                chart_head(title, subtitle)
            with head_r:
                log_on = chart_menu(key, log_key, info_key)
        else:
            chart_head(title, subtitle)
            log_on = False
        yield log_on


def page_header(
    title: str,
    subtitle: str,
    icon: str,
    *,
    vals: dict | None = None,
    show_filters: bool = False,
    link_page=None,
    link_label: str = "",
    link_icon: str = "",
) -> None:
    """Judul halaman + aksi kanan (filter untuk halaman analisis, tautan untuk halaman lain)."""
    left, right = st.columns([2.75, 1.05], vertical_alignment="bottom", gap="medium")
    with left:
        st.title(title, icon=icon, anchor=False)
        st.markdown(f'<div class="page-desc">{subtitle}</div>', unsafe_allow_html=True)
    with right:
        if show_filters and vals is not None:
            filter_toolbar(vals)
        elif link_page is not None:
            st.page_link(link_page, label=link_label, icon=link_icon, width="stretch")


def topbar_link(label: str, href: str, tooltip: str = "") -> None:
    """Tautan kecil di bilah atas (di samping menu Streamlit ⋮)."""
    st.markdown(
        '<div class="topbar-action-wrap">'
        f'<a class="topbar-action" href="{html.escape(href)}" target="_blank" rel="noopener noreferrer"'
        f' title="{html.escape(tooltip)}">'
        '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">'
        '<path d="M22.7 19l-9.1-9.1c.9-2.3.4-5-1.5-6.9-2-2-5-2.4-7.4-1.3L9 6 6 9 1.6 4.7'
        'C.4 7.1.9 10.1 2.9 12.1c1.9 1.9 4.6 2.4 6.9 1.5l9.1 9.1c.4.4 1 .4 1.4 0l2.3-2.3'
        'c.5-.4.5-1.1.1-1.4z"/></svg>'
        f'<span>{html.escape(label)}</span></a></div>',
        unsafe_allow_html=True,
    )


# =============================================================================
# 4. MUAT DATA, OPSI FILTER & HELPER TABEL
# =============================================================================
df, n_raw = load_data()
art = train_models()
rf_metrics = art["metrics"]["rf"]
lr_metrics = art["metrics"]["lr"]
test_df = art["test_df"]

brand_options = sorted(df["brand"].unique().tolist())
fuel_options = sorted(df["fuel"].unique().tolist())
trans_options = df["transmission"].value_counts().index.tolist()
seller_options = df["seller_type"].value_counts().index.tolist()
owner_options = df["owner"].value_counts().index.tolist()
year_min, year_max = int(df["year"].min()), int(df["year"].max())

FILTER_WIDGET = {"brand": "f_brand", "fuel": "f_fuel", "trans": "f_trans", "year": "f_year"}
FILTER_STORE = {"brand": "p_brand", "fuel": "p_fuel", "trans": "p_trans", "year": "p_year"}
DEFAULT_YEAR_RANGE = (year_min, year_max)


def _persist_filter(field: str) -> None:
    """Simpan pilihan filter ke kunci non-widget agar bertahan saat pindah halaman."""
    st.session_state[FILTER_STORE[field]] = st.session_state.get(FILTER_WIDGET[field])


def reset_filters_cb() -> None:
    for key in list(FILTER_WIDGET.values()) + list(FILTER_STORE.values()):
        st.session_state.pop(key, None)


def current_filters() -> dict:
    year_val = st.session_state.get(FILTER_STORE["year"], DEFAULT_YEAR_RANGE)
    if not isinstance(year_val, (tuple, list)) or len(year_val) != 2:
        year_val = DEFAULT_YEAR_RANGE
    return {
        "brand": list(st.session_state.get(FILTER_STORE["brand"], [])),
        "fuel": list(st.session_state.get(FILTER_STORE["fuel"], [])),
        "trans": list(st.session_state.get(FILTER_STORE["trans"], [])),
        "year": (int(year_val[0]), int(year_val[1])),
    }


def filters_active_count(vals: dict) -> int:
    count = int(bool(vals["brand"])) + int(bool(vals["fuel"])) + int(bool(vals["trans"]))
    count += int(tuple(vals["year"]) != DEFAULT_YEAR_RANGE)
    return count


def apply_filters(full_df: pd.DataFrame, vals: dict) -> pd.DataFrame:
    result = full_df.copy()
    if vals["brand"]:
        result = result[result["brand"].isin(vals["brand"])]
    if vals["fuel"]:
        result = result[result["fuel"].isin(vals["fuel"])]
    if vals["trans"]:
        result = result[result["transmission"].isin(vals["trans"])]
    result = result[result["year"].between(int(vals["year"][0]), int(vals["year"][1]))]
    return result.copy()


def filter_summary(f: pd.DataFrame, active: int) -> str:
    if active:
        return f"Menampilkan <b>{len(f):,}</b> dari {len(df):,} mobil &middot; <b>{active}</b> filter aktif.".replace(",", ".")
    return f"Menampilkan seluruh <b>{len(df):,}</b> mobil bersih.".replace(",", ".")


def filter_toolbar(vals: dict) -> None:
    active = filters_active_count(vals)
    c_reset, c_filter = st.columns([1, 1], gap="small")
    with c_reset:
        st.button(
            "Reset",
            icon=":material/restart_alt:",
            on_click=reset_filters_cb,
            disabled=active == 0,
            width="stretch",
            help="Kembalikan semua filter ke kondisi awal",
        )
    with c_filter:
        label = f"Filters · {active}" if active else "Filters"
        with st.popover(label, icon=":material/tune:", width="stretch"):
            st.markdown('<div class="filter-title">Filter data</div>', unsafe_allow_html=True)
            st.pills(
                "Merek",
                brand_options,
                selection_mode="multi",
                default=vals["brand"],
                key=FILTER_WIDGET["brand"],
                on_change=_persist_filter,
                args=("brand",),
            )
            st.pills(
                "Bahan bakar",
                fuel_options,
                selection_mode="multi",
                default=vals["fuel"],
                key=FILTER_WIDGET["fuel"],
                on_change=_persist_filter,
                args=("fuel",),
            )
            st.pills(
                "Transmisi",
                trans_options,
                selection_mode="multi",
                default=vals["trans"],
                key=FILTER_WIDGET["trans"],
                on_change=_persist_filter,
                args=("trans",),
            )
            st.slider(
                "Rentang tahun produksi",
                year_min,
                year_max,
                value=vals["year"],
                step=1,
                key=FILTER_WIDGET["year"],
                on_change=_persist_filter,
                args=("year",),
            )
            st.caption(
                "Kosongkan pilihan untuk menampilkan semua. Filter hanya berlaku di halaman "
                "Sebaran Harga dan Faktor Penentu."
            )


def default_index(options: list, preferred) -> int:
    return options.index(preferred) if preferred in options else 0


def comparison_frame(m_rf: dict, m_lr: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Model": "Random Forest (terpilih)",
                "MAE": inr(m_rf["MAE"]),
                "RMSE": inr(m_rf["RMSE"]),
                "R²": dec_id(m_rf["R2"], 3),
            },
            {
                "Model": "Linear Regression (baseline)",
                "MAE": inr(m_lr["MAE"]),
                "RMSE": inr(m_lr["RMSE"]),
                "R²": dec_id(m_lr["R2"], 3),
            },
        ]
    )


def errors_frame(tdf: pd.DataFrame) -> pd.DataFrame:
    top = tdf.sort_values("abs_error", ascending=False).head(5).reset_index(drop=True)
    return pd.DataFrame(
        {
            "#": range(1, len(top) + 1),
            "Mobil": top["name"].astype(str),
            "Harga aktual": [inr(v) for v in top["selling_price"]],
            "Prediksi": [inr(v) for v in top["pred_rf"]],
            "Selisih": [inr(v) for v in top["abs_error"]],
        }
    )


def similar_frame(similar: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Mobil": similar["name"].astype(str).values,
            "Tahun": similar["year"].astype(int).values,
            "Jarak tempuh (km)": [f"{v:,.0f}".replace(",", ".") for v in similar["km_driven"]],
            "Transmisi": similar["transmission"].astype(str).values,
            "Harga": [inr(v) for v in similar["selling_price"]],
        }
    )


def filtered_csv(f: pd.DataFrame) -> bytes:
    cols = [
        "name", "year", "km_driven", "fuel", "seller_type", "transmission",
        "owner", "selling_price", "brand", "car_age",
    ]
    return f[cols].to_csv(index=False).encode("utf-8-sig")


def evaluation_csv(tdf: pd.DataFrame) -> bytes:
    cols = [
        "name", "year", "km_driven", "fuel", "seller_type", "transmission", "owner",
        "brand", "car_age", "selling_price", "pred_rf", "pred_lr", "residual",
        "abs_error", "bucket",
    ]
    out = tdf[cols].copy()
    out["bucket"] = out["bucket"].astype(str)
    return out.to_csv(index=False).encode("utf-8-sig")


# =============================================================================
# 5. HALAMAN 1 — SEBARAN HARGA
# =============================================================================
def render_distribution_page() -> None:
    vals = current_filters()
    f = apply_filters(df, vals)
    active = filters_active_count(vals)
    page_header(
        "Sebaran Harga",
        "Sebaran harga, outlier, dan hubungan tahun dengan harga. " + filter_summary(f, active),
        ":material/bar_chart:",
        vals=vals,
        show_filters=True,
    )

    if f.empty:
        st.info(
            "Tidak ada mobil yang cocok dengan filter. Longgarkan filter di kanan atas atau tekan **Reset**.",
            icon=":material/info:",
        )
        return

    prices = f["selling_price"].astype(float)
    median_price = float(prices.median())
    mean_price = float(prices.mean())
    mean_km = float(f["km_driven"].mean())
    median_km = float(f["km_driven"].median())
    price_max = float(prices.max())

    k1, k2, k3, k4 = st.columns(4, gap="small")
    with k1:
        st.metric(
            "Jumlah mobil",
            f"{len(f):,}".replace(",", "."),
            border=True,
            icon=":material/directions_car:",
            help=f"Jumlah mobil yang lolos filter. Total data bersih: {len(df)}.",
        )
    with k2:
        st.metric(
            "Harga median",
            inr(median_price),
            border=True,
            icon=":material/price_check:",
            help="Nilai tengah: 50% mobil berharga di bawah angka ini dan 50% di atasnya. Lebih tahan terhadap harga ekstrem daripada rata-rata.",
        )
    with k3:
        st.metric(
            "Harga rata-rata",
            inr(mean_price),
            delta=signed_inr(mean_price - median_price),
            delta_color="off",
            delta_arrow="off",
            delta_description="vs median",
            border=True,
            icon=":material/payments:",
            help="Rata-rata harga. Bisa tertarik ke atas oleh mobil mewah.",
        )
    with k4:
        st.metric(
            "Rata-rata jarak tempuh",
            f"{mean_km:,.0f}".replace(",", ".") + " km",
            delta=signed_num(mean_km - median_km, " km"),
            delta_color="off",
            delta_arrow="off",
            delta_description="vs median",
            border=True,
            icon=":material/speed:",
            help=f"Median jarak tempuh {median_km:,.0f} km. Rata-rata bisa tertarik oleh mobil berjarak sangat tinggi.".replace(",", "."),
        )

    # --- Baris 1: histogram + boxplot ---
    left, right = st.columns([3, 2], gap="small")
    with left:
        with chart_card(
            "hist",
            "Distribusi Harga Jual",
            f"Sebaran harga dari {len(f):,} mobil terfilter. Garis putus-putus = median ({inr(median_price)}).".replace(",", "."),
            log_key="dist_log",
            info_key="hist_price",
        ) as log_scale:
            if log_scale:
                # Histogram Plotly pada sumbu log tidak menghitung bin dengan benar, jadi
                # harga ditransformasi ke log10 dan digambar sebagai batang dengan lebar bin
                # yang seragam di ruang log; label sumbu x tetap menampilkan harga asli.
                log_prices = np.log10(prices.astype(float))
                lo, hi = float(log_prices.min()), float(log_prices.max())
                if hi - lo < 0.1:
                    lo, hi = lo - 0.05, hi + 0.05
                counts, edges = np.histogram(log_prices, bins=18, range=(lo, hi))
                widths = np.diff(edges) * 0.9
                centers = (edges[:-1] + edges[1:]) / 2
                bin_labels = [f"{inr_short(10 ** a)} – {inr_short(10 ** b)}" for a, b in zip(edges[:-1], edges[1:])]
                fig = go.Figure(
                    go.Bar(
                        x=centers,
                        y=counts,
                        width=widths,
                        opacity=0.92,
                        customdata=bin_labels,
                        hovertemplate="Harga: %{customdata}<br>Jumlah mobil: %{y}<extra></extra>",
                    )
                )
                fig.add_vline(x=float(np.log10(median_price)), line=dict(color=PLOT_ORANGE, dash="dash", width=2))
                base_layout(fig, height=340)
                ticks = [t for t in LOG_PRICE_TICKS if t <= price_max * 1.35]
                fig.update_xaxes(
                    title=None,
                    type="linear",
                    tickvals=[float(np.log10(t)) for t in ticks],
                    ticktext=[inr_short(t) for t in ticks],
                    range=[lo - 0.04, hi + 0.04],
                )
                fig.update_yaxes(title=None, rangemode="tozero")
            else:
                fig = go.Figure(
                    go.Histogram(
                        x=prices,
                        nbinsx=30,
                        opacity=0.92,
                        customdata=[inr(v) for v in prices],
                        hovertemplate="Harga: %{customdata}<br>Jumlah mobil: %{y}<extra></extra>",
                    )
                )
                # Garis median oranye: kontras di latar terang maupun gelap.
                fig.add_vline(x=median_price, line=dict(color=PLOT_ORANGE, dash="dash", width=2))
                base_layout(fig, height=340)
                fig.update_layout(bargap=0.08)
                set_price_ticks(fig, "x", price_max)
                fig.update_xaxes(title=None)
                fig.update_yaxes(title=None, rangemode="tozero")
            st.plotly_chart(fig, theme="streamlit", config=PLOT_CONFIG, key="hist_price")

    with right:
        with chart_card(
            "box",
            "Harga per Kelompok",
            "Bandingkan median & sebaran harga antar kelompok. Titik = outlier.",
            log_key="box_log",
            info_key="box_price",
        ) as box_log:
            group_map = {"Transmisi": "transmission", "Bahan bakar": "fuel", "Jenis penjual": "seller_type"}
            st.caption("Kelompokkan berdasarkan")
            group_label = st.segmented_control(
                "Kelompokkan berdasarkan",
                list(group_map.keys()),
                selection_mode="single",
                default="Transmisi",
                required=True,
                key="dist_group",
                label_visibility="collapsed",
            ) or "Transmisi"
            gcol = group_map[group_label]
            order = f.groupby(gcol)["selling_price"].median().sort_values(ascending=False).index.tolist()
            # Satu trace per kelompok tanpa warna eksplisit: colorway tema Streamlit yang mewarnai.
            fig_box = go.Figure()
            for value in order:
                sub = f[f[gcol] == value]
                if sub.empty:
                    continue
                fig_box.add_trace(
                    go.Box(
                        y=sub["selling_price"],
                        name=str(value),
                        boxpoints="outliers",
                        width=0.55,
                        marker=dict(size=4, opacity=0.65),
                        line=dict(width=1.6),
                    )
                )
            base_layout(fig_box, height=340)
            fig_box.update_layout(showlegend=False, boxmode="group")
            if box_log:
                fig_box.update_yaxes(type="log")
            set_price_ticks(fig_box, "y", price_max, log=box_log)
            fig_box.update_xaxes(
                title=None,
                type="category",
                categoryorder="array",
                categoryarray=[str(v) for v in order],
            )
            fig_box.update_yaxes(title=None)
            st.plotly_chart(fig_box, theme="streamlit", config=PLOT_CONFIG, key="box_price")

    # --- Baris 2: scatter tahun vs harga + ringkasan outlier ---
    left2, right2 = st.columns([3, 2], gap="small")
    with left2:
        with chart_card(
            "scatter_year",
            "Harga vs Tahun Produksi",
            "Tiap titik = satu mobil. Garis putus-putus = tren linear.",
            info_key="scatter_year",
        ):
            fig_sc = go.Figure()
            for trans_value in f["transmission"].value_counts().index.tolist():
                sub = f[f["transmission"] == trans_value]
                fig_sc.add_trace(
                    go.Scatter(
                        x=sub["year"],
                        y=sub["selling_price"],
                        mode="markers",
                        name=str(trans_value),
                        marker=dict(size=8, opacity=0.78),
                        customdata=np.column_stack([sub["name"], [inr(v) for v in sub["selling_price"]]]),
                        hovertemplate="<b>%{customdata[0]}</b><br>Tahun: %{x}<br>Harga: %{customdata[1]}<extra>"
                        + html.escape(str(trans_value))
                        + "</extra>",
                    )
                )
            if len(f) >= 3 and f["year"].nunique() > 1:
                coef = np.polyfit(f["year"].astype(float), f["selling_price"].astype(float), 1)
                xs = np.array([f["year"].min(), f["year"].max()], dtype=float)
                fig_sc.add_trace(
                    go.Scatter(
                        x=xs,
                        y=np.polyval(coef, xs),
                        mode="lines",
                        name="Tren",
                        line=dict(width=2, dash="dash"),
                        hoverinfo="skip",
                    )
                )
            base_layout(fig_sc, height=340, legend=True)
            set_price_ticks(fig_sc, "y", price_max)
            fig_sc.update_xaxes(title=None, dtick=4)
            fig_sc.update_yaxes(title=None)
            st.plotly_chart(fig_sc, theme="streamlit", config=PLOT_CONFIG, key="scatter_year")

    with right2:
        with chart_card(
            "outlier",
            "Outlier Harga (Metode IQR)",
            "Batas atas = Q3 + 1,5 × IQR. Outlier tetap dipakai karena mobil mewah memang valid.",
            info_key="outlier",
        ):
            q1, q3 = float(prices.quantile(0.25)), float(prices.quantile(0.75))
            iqr = q3 - q1
            upper = q3 + 1.5 * iqr
            outliers = f[f["selling_price"] > upper]
            out_pct = len(outliers) / len(f) * 100 if len(f) else 0.0
            top_row = f.loc[prices.idxmax()]
            top_name = textwrap.shorten(str(top_row["name"]), width=30, placeholder="…")
            st.markdown(
                '<div class="stat-pair">'
                f'<div class="stat-box"><div class="stat-num">{len(outliers)}</div><div class="stat-lab">mobil di atas batas</div></div>'
                f'<div class="stat-box"><div class="stat-num">{dec_id(out_pct, 1)}%</div><div class="stat-lab">dari data terfilter</div></div>'
                "</div>"
                f'<div class="kv"><span>Batas atas outlier</span><b>{inr(upper)}</b></div>'
                f'<div class="kv"><span>Harga tertinggi</span><b>{inr(price_max)}</b></div>'
                f'<div class="kv"><span>Contoh ekstrem</span><b title="{html.escape(str(top_row["name"]))}">{html.escape(top_name)}</b></div>'
                '<div class="analyst-note"><b>Catatan.</b> Harga ekstrem membuat model kesulitan memprediksi segmen mobil mewah — '
                "lihat buktinya di halaman <b>Aktual vs Prediksi</b>.</div>",
                unsafe_allow_html=True,
            )

    # --- Baris 3: unduh data & pintasan kalkulator ---
    foot_l, foot_r1, foot_r2 = st.columns([2.6, 1.05, 1.05], vertical_alignment="center", gap="small")
    with foot_l:
        st.caption(f"Data terfilter: {len(f):,} mobil · unduh sebagai CSV (UTF-8) untuk analisis lanjutan.".replace(",", "."))
    with foot_r1:
        st.download_button(
            "Unduh CSV",
            data=filtered_csv(f),
            file_name="mobil_terfilter.csv",
            mime="text/csv",
            icon=":material/download:",
            on_click="ignore",
            width="stretch",
        )
    with foot_r2:
        st.page_link(
            calc_page,
            label="Buka Kalkulator",
            icon=":material/calculate:",
            width="stretch",
        )


# =============================================================================
# 6. HALAMAN 2 — FAKTOR PENENTU
# =============================================================================
def render_factors_page() -> None:
    vals = current_filters()
    f = apply_filters(df, vals)
    active = filters_active_count(vals)
    page_header(
        "Faktor Penentu",
        "Fitur yang paling menentukan harga dan hubungan antar fitur numerik. " + filter_summary(f, active),
        ":material/query_stats:",
        vals=vals,
        show_filters=True,
    )

    if f.empty:
        st.info(
            "Tidak ada mobil yang cocok dengan filter. Longgarkan filter di kanan atas atau tekan **Reset**.",
            icon=":material/info:",
        )
        return

    fi = art["fi_group"].sort_values("importance", ascending=True).copy()
    fi["pct"] = fi["importance"] * 100
    fi["pct_label"] = fi["pct"].map(lambda v: f"{dec_id(v, 1)}%")
    top3 = set(fi.sort_values("pct", ascending=False).head(3)["Label"])
    fi_top = fi[fi["Label"].isin(top3)]
    fi_rest = fi[~fi["Label"].isin(top3)]

    left, right = st.columns([3, 2], gap="small")
    with left:
        with chart_card(
            "feat_imp",
            "Faktor Paling Berpengaruh",
            "Kontribusi tiap fitur pada model Random Forest (fitur kategori digabung dari one-hot encoding). "
            "Model dilatih pada seluruh data latih, jadi angka ini tidak berubah oleh filter.",
            info_key="feat_imp",
        ):

            def _fi_trace(rows: pd.DataFrame, muted: bool) -> go.Bar:
                return go.Bar(
                    x=rows["pct"],
                    y=rows["Label"],
                    orientation="h",
                    marker=dict(color=PLOT_MUTED_BAR) if muted else None,
                    text=rows["pct_label"],
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=11),
                    customdata=rows[["pct_label"]].values,
                    hovertemplate="<b>%{y}</b><br>Kontribusi: %{customdata[0]}<extra></extra>",
                )

            # Trace pertama (top 3) memakai warna utama colorway tema; sisanya batang redup.
            fig_fi = go.Figure([_fi_trace(fi_top, muted=False), _fi_trace(fi_rest, muted=True)])
            base_layout(fig_fi, height=360)
            fig_fi.update_xaxes(title=None, ticksuffix="%", range=[0, float(fi["pct"].max()) * 1.24])
            fig_fi.update_yaxes(
                title=None,
                showgrid=False,
                type="category",
                categoryorder="array",
                categoryarray=fi["Label"].tolist(),
            )
            st.plotly_chart(fig_fi, theme="streamlit", config=PLOT_CONFIG, key="feat_imp")

    with right:
        with chart_card(
            "corr",
            "Korelasi Fitur Numerik",
            "Kekuatan hubungan linear tiap fitur dengan harga (rentang −1 s.d. +1).",
            info_key="corr_heat",
        ):
            num_cols = ["year", "car_age", "km_driven", "selling_price"]
            if len(f) < 2:
                st.info("Data terfilter terlalu sedikit untuk menghitung korelasi.", icon=":material/info:")
            else:
                corr = f[num_cols].corr(numeric_only=True)
                labels = ["Tahun", "Umur", "Jarak tempuh", "Harga"]
                z = corr.fillna(0).values
                fig_heat = go.Figure(
                    go.Heatmap(
                        z=z,
                        x=labels,
                        y=labels,
                        zmin=-1,
                        zmax=1,
                        # Skala divergen berbasis alpha: menyatu dengan warna kartu terang/gelap,
                        # dan teks memakai warna teks native tema (selalu kontras).
                        colorscale=HEAT_COLORSCALE,
                        text=[[dec_id(v, 2) for v in row] for row in z],
                        texttemplate="%{text}",
                        textfont=dict(size=11, color="#FFFFFF"),
                        hovertemplate="%{y} vs %{x}<br>r = %{z:.2f}<extra></extra>",
                        colorbar=dict(
                            thickness=10,
                            outlinewidth=0,
                            tickfont=dict(size=10),
                            len=0.82,
                            tickvals=[-1, 0, 1],
                        ),
                        xgap=3,
                        ygap=3,
                    )
                )
                base_layout(fig_heat, height=360, margin=dict(l=6, r=6, t=24, b=6))
                fig_heat.update_yaxes(autorange="reversed", showgrid=False)
                fig_heat.update_xaxes(showgrid=False)
                st.plotly_chart(fig_heat, theme="streamlit", config=PLOT_CONFIG, key="corr_heat")
                st.markdown(
                    '<div class="chart-footnote">Catatan: Umur = tahun termuda − tahun produksi, sehingga korelasinya '
                    "dengan Tahun = −1 (cermin).</div>",
                    unsafe_allow_html=True,
                )

    left2, right2 = st.columns([3, 2], gap="small")
    with left2:
        with chart_card(
            "brand_median",
            "Median Harga per Merek",
            "10 merek dengan median harga tertinggi (hanya merek dengan minimal 5 mobil).",
            info_key="brand_median",
        ):
            brand_stats = (
                f.groupby("brand")
                .agg(n=("selling_price", "size"), median=("selling_price", "median"))
                .reset_index()
            )
            qualified = brand_stats[brand_stats["n"] >= 5]
            if qualified.empty:
                qualified = brand_stats
            qualified = (
                qualified.sort_values("median", ascending=False)
                .head(10)
                .sort_values("median", ascending=True)
            )
            qualified["ylabel"] = [f"{b} (n={int(n)})" for b, n in zip(qualified["brand"], qualified["n"])]
            qualified["short"] = [inr_short(v) for v in qualified["median"]]
            qualified["full"] = [inr(v) for v in qualified["median"]]

            def _brand_trace(rows: pd.DataFrame) -> go.Bar:
                return go.Bar(
                    x=rows["median"],
                    y=rows["ylabel"],
                    orientation="h",
                    text=rows["short"],
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=11),
                    customdata=rows[["full"]].values,
                    hovertemplate="<b>%{y}</b><br>Median harga: %{customdata[0]}<extra></extra>",
                )

            # Dua trace tanpa warna eksplisit: merek lain = warna utama, median tertinggi = warna aksen.
            fig_brand = go.Figure([_brand_trace(qualified.iloc[:-1]), _brand_trace(qualified.iloc[-1:])])
            base_layout(fig_brand, height=360)
            set_price_ticks(fig_brand, "x", float(qualified["median"].max()), pad=1.30)
            fig_brand.update_xaxes(title=None)
            fig_brand.update_yaxes(
                title=None,
                showgrid=False,
                type="category",
                categoryorder="array",
                categoryarray=qualified["ylabel"].tolist(),
            )
            st.plotly_chart(fig_brand, theme="streamlit", config=PLOT_CONFIG, key="brand_median")

    with right2:
        with chart_card(
            "cat_median",
            "Median Harga per Kelompok",
            "Pilih kategori yang ingin dibandingkan. Label sumbu menunjukkan jumlah mobil (n).",
            info_key="cat_median",
        ):
            # Label pendek agar keempat opsi muat dalam satu baris pada kolom 2/5.
            cat_map = {
                "Transmisi": "transmission",
                "Bahan bakar": "fuel",
                "Penjual": "seller_type",
                "Pemilik": "owner",
            }
            st.caption("Kelompokkan berdasarkan")
            cat_label = st.segmented_control(
                "Kelompokkan berdasarkan",
                list(cat_map.keys()),
                selection_mode="single",
                default="Transmisi",
                required=True,
                key="factor_cat",
                label_visibility="collapsed",
            ) or "Transmisi"
            col = cat_map[cat_label]
            cat_stats = (
                f.groupby(col)
                .agg(n=("selling_price", "size"), median=("selling_price", "median"))
                .reset_index()
                .sort_values("median", ascending=True)
            )
            cat_stats["ylabel"] = [f"{v} (n={int(n)})" for v, n in zip(cat_stats[col], cat_stats["n"])]
            cat_stats["short"] = [inr_short(v) for v in cat_stats["median"]]
            cat_stats["full"] = [inr(v) for v in cat_stats["median"]]
            n_cats = len(cat_stats)
            bar_width = 0.42 if n_cats <= 2 else 0.55 if n_cats <= 4 else 0.68

            def _cat_trace(rows: pd.DataFrame) -> go.Bar:
                return go.Bar(
                    y=rows["ylabel"],
                    x=rows["median"],
                    orientation="h",
                    width=bar_width,
                    text=rows["short"],
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=11),
                    customdata=rows[["full"]].values,
                    hovertemplate="<b>%{y}</b><br>Median harga: %{customdata[0]}<extra></extra>",
                )

            fig_cat = go.Figure([_cat_trace(cat_stats.iloc[:-1]), _cat_trace(cat_stats.iloc[-1:])])
            base_layout(fig_cat, height=360)
            set_price_ticks(fig_cat, "x", float(cat_stats["median"].max()), pad=1.32)
            fig_cat.update_xaxes(title=None)
            fig_cat.update_yaxes(
                title=None,
                showgrid=False,
                type="category",
                categoryorder="array",
                categoryarray=cat_stats["ylabel"].tolist(),
            )
            st.plotly_chart(fig_cat, theme="streamlit", config=PLOT_CONFIG, key="cat_median")

    # --- Catatan analis (dinamis dari data & model) ---
    fi_series = art["fi_group"].set_index("Fitur")["importance"].sort_values(ascending=False)
    top_two = fi_series.head(2)
    top_two_pct = float(top_two.sum() * 100)
    first_name = FEATURE_LABELS.get(top_two.index[0], top_two.index[0]).lower()
    second_name = FEATURE_LABELS.get(top_two.index[1], top_two.index[1]).lower()
    corr_age = float(df["car_age"].corr(df["selling_price"]))
    corr_km = float(df["km_driven"].corr(df["selling_price"]))
    corr_year = float(df["year"].corr(df["selling_price"]))

    with st.container(border=True):
        st.markdown('<div class="note-eyebrow">Catatan analis</div>', unsafe_allow_html=True)
        st.markdown(
            '<ul class="analyst-list">'
            f"<li><b>{first_name.capitalize()} ({dec_id(top_two.iloc[0] * 100, 1)}%) dan "
            f"{second_name} ({dec_id(top_two.iloc[1] * 100, 1)}%)</b> menyumbang "
            f"{dec_id(top_two_pct, 1)}% keputusan model — hampir setengahnya.</li>"
            f"<li>Korelasi umur mobil dengan harga <b>{dec_id(corr_age, 2)}</b> dan jarak tempuh "
            f"<b>{dec_id(corr_km, 2)}</b>: makin tua dan makin jauh, harga cenderung makin rendah.</li>"
            f"<li>Tahun produksi saja tidak cukup: korelasinya dengan harga hanya <b>{dec_id(corr_year, 2)}</b>. "
            "Merek, transmisi, dan bahan bakar ikut menjadi pembeda penting.</li>"
            "</ul>",
            unsafe_allow_html=True,
        )


# =============================================================================
# 7. HALAMAN 3 — AKTUAL VS PREDIKSI
# =============================================================================
def render_model_page() -> None:
    m_rf = art["metrics"]["rf"]
    m_lr = art["metrics"]["lr"]
    tdf = art["test_df"]
    bs_all = art["bucket_stats"]
    bs = bs_all[bs_all["Jumlah"] > 0].copy()
    worst_idx = bs["MAE"].idxmax()
    best_idx = bs["MAE"].idxmin()
    worst = bs.loc[worst_idx]
    best = bs.loc[best_idx]

    topbar_link(
        "Betulin Fitur",
        FEEDBACK_URL,
        "Laporkan bug atau usulkan perbaikan fitur (membuka GitHub Issues)",
    )
    page_header(
        "Aktual vs Prediksi",
        f"Evaluasi model pada {art['n_test']} data uji (20% data) yang tidak dipakai saat pelatihan. "
        "Split sama dengan notebook: <code>train_test_split(test_size=0.2, random_state=42)</code>. "
        "Halaman ini memakai seluruh data uji, tidak terpengaruh filter.",
        ":material/fact_check:",
    )

    # --- KPI: delta jujur Random Forest terhadap baseline Linear Regression ---
    k1, k2, k3, k4 = st.columns(4, gap="small")
    with k1:
        st.metric(
            "MAE Random Forest",
            inr(m_rf["MAE"]),
            delta=signed_inr(m_rf["MAE"] - m_lr["MAE"]),
            delta_color="inverse",
            delta_description="vs Linear Regression",
            border=True,
            icon=":material/straighten:",
            help="MAE = rata-rata selisih absolut prediksi dalam rupiah; makin kecil makin baik. "
            "Random Forest sedikit lebih tinggi daripada Linear Regression di metrik ini.",
        )
    with k2:
        st.metric(
            "RMSE Random Forest",
            inr(m_rf["RMSE"]),
            delta=signed_inr(m_rf["RMSE"] - m_lr["RMSE"]),
            delta_color="inverse",
            delta_description="vs Linear Regression",
            border=True,
            icon=":material/bolt:",
            help="RMSE = akar rata-rata kuadrat selisih; menghukum galat besar lebih berat. Makin kecil makin baik.",
        )
    with k3:
        r2_diff = m_rf["R2"] - m_lr["R2"]
        st.metric(
            "R² Random Forest",
            dec_id(m_rf["R2"], 3),
            delta=("+" if r2_diff > 0 else "") + dec_id(r2_diff, 3),
            delta_description="vs Linear Regression",
            border=True,
            icon=":material/insights:",
            help="R² = porsi variasi harga yang bisa dijelaskan model. Makin mendekati 1 makin baik.",
        )
    with k4:
        st.metric(
            "Data uji",
            f"{art['n_test']} mobil",
            border=True,
            icon=":material/science:",
            help=f"20% dari {len(df)} mobil bersih ({art['n_test']} mobil) disisihkan untuk pengujian dan tidak dipakai saat pelatihan. "
            f"Data latih: {art['n_train']} mobil.",
        )

    # --- Perbandingan model + cara membaca metrik ---
    comp_left, comp_right = st.columns([3, 2], gap="small")
    with comp_left:
        with chart_card(
            "compare",
            "Perbandingan Kinerja Model",
            "Random Forest (terpilih) vs Linear Regression (baseline) pada data uji.",
            info_key="compare",
        ):
            st.dataframe(
                comparison_frame(m_rf, m_lr),
                hide_index=True,
                width="stretch",
                height="content",
                column_config={
                    "Model": st.column_config.TextColumn("Model"),
                    "MAE": st.column_config.TextColumn("MAE", alignment="right"),
                    "RMSE": st.column_config.TextColumn("RMSE", alignment="right"),
                    "R²": st.column_config.TextColumn("R²", alignment="right"),
                },
            )
            st.markdown(
                '<div class="analyst-note"><b>Kenapa Random Forest dipilih?</b> RMSE lebih rendah (kesalahan ekstrem lebih ditekan) '
                f"dan R² lebih tinggi ({dec_id(m_rf['R2'], 3)} vs {dec_id(m_lr['R2'], 3)}: variasi harga yang bisa dijelaskan model). "
                f"<b>Catatan jujur:</b> MAE Linear Regression sedikit lebih rendah ({inr(m_lr['MAE'])} vs {inr(m_rf['MAE'])}), "
                "jadi Random Forest unggul pada kesalahan besar, bukan pada rata-rata kesalahan kecil.</div>",
                unsafe_allow_html=True,
            )
    with comp_right:
        with chart_card(
            "metric_help",
            "Cara Membaca Metrik",
            "Arti singkat tiap angka pada data uji.",
        ):
            st.markdown(
                f'<div class="kv"><span><b>MAE</b> — rata-rata selisih prediksi</span><b>{inr(m_rf["MAE"])}</b></div>'
                f'<div class="kv"><span><b>RMSE</b> — peka terhadap galat besar</span><b>{inr(m_rf["RMSE"])}</b></div>'
                f'<div class="kv"><span><b>R²</b> — porsi variasi harga terjelaskan</span><b>{dec_id(m_rf["R2"] * 100, 1)}%</b></div>'
                '<div class="analyst-note">Semakin kecil MAE &amp; RMSE, semakin akurat. Semakin mendekati 1 R², '
                "semakin baik model menjelaskan perbedaan harga.</div>",
                unsafe_allow_html=True,
            )

    # --- Scatter aktual vs prediksi + residual ---
    left, right = st.columns([3, 2], gap="small")
    with left:
        with chart_card(
            "actual",
            "Aktual vs Prediksi — Random Forest",
            "Titik makin dekat ke garis putus-putus (prediksi = aktual), makin akurat. Warna = rentang harga aktual.",
            log_key="scatter_log",
            info_key="actual_vs_pred",
        ) as log_scatter:
            max_p = float(max(tdf["selling_price"].max(), tdf["pred_rf"].max())) * 1.05
            x_lo, y_lo = float(tdf["selling_price"].min()), float(tdf["pred_rf"].min())
            pos_lo = [v for v in (x_lo, y_lo) if v > 0]
            # Linear: garis y=x nyaris dari nol. Log: mulai sedikit di bawah data positif terkecil.
            min_p = (min(pos_lo) * 0.9) if (log_scatter and pos_lo) else max(min(x_lo, y_lo), 1.0) * 0.9
            fig_as = go.Figure()
            # Tanpa warna eksplisit: 4 rentang harga memakai 4 warna pertama colorway tema.
            for label in PRICE_LABELS:
                sub = tdf[tdf["bucket"] == label]
                if sub.empty:
                    continue
                fig_as.add_trace(
                    go.Scatter(
                        x=sub["selling_price"],
                        y=sub["pred_rf"],
                        mode="markers",
                        name=str(label),
                        marker=dict(size=9, opacity=0.88),
                        customdata=np.column_stack(
                            [
                                sub["name"],
                                [inr(v) for v in sub["selling_price"]],
                                [inr(v) for v in sub["pred_rf"]],
                                [inr(v) for v in sub["abs_error"]],
                            ]
                        ),
                        hovertemplate="<b>%{customdata[0]}</b><br>Aktual: %{customdata[1]}<br>Prediksi: %{customdata[2]}"
                        "<br>Selisih: %{customdata[3]}<extra>" + str(label) + "</extra>",
                    )
                )
            fig_as.add_trace(
                go.Scatter(
                    x=[min_p, max_p],
                    y=[min_p, max_p],
                    mode="lines",
                    name="Prediksi sempurna",
                    line=dict(color=PLOT_REF, dash="dash", width=2),
                    hoverinfo="skip",
                )
            )
            base_layout(fig_as, height=390, legend=True)
            if log_scatter:
                log_lo, log_hi = float(np.log10(min_p)), float(np.log10(max_p))
                fig_as.update_xaxes(type="log", range=[log_lo, log_hi])
                fig_as.update_yaxes(type="log", range=[log_lo, log_hi])
            # Saat log, pakai tick lebih jarang (50 rb, 200 rb, 1 jt, 5 jt) agar sumbu tidak padat.
            set_price_ticks(fig_as, "x", max_p, log=log_scatter, pad=1.0, tick_step=2)
            set_price_ticks(fig_as, "y", max_p, log=log_scatter, pad=1.0, tick_step=2)
            fig_as.update_xaxes(title=None)
            fig_as.update_yaxes(title=None)
            fig_as.update_layout(legend=dict(font=dict(size=10.5)))
            st.plotly_chart(fig_as, theme="streamlit", config=PLOT_CONFIG, key="actual_vs_pred")

    with right:
        with chart_card(
            "residual",
            "Distribusi Residual",
            "Residual = prediksi − aktual. Idealnya rapat dan seimbang di sekitar nol.",
            info_key="residual",
        ):
            res = tdf["residual"].astype(float)
            fig_res = go.Figure(
                go.Histogram(
                    x=res,
                    nbinsx=24,
                    marker=dict(color=PLOT_TEAL),
                    opacity=0.9,
                    customdata=[inr(v) for v in res],
                    hovertemplate="Residual: %{customdata}<br>Jumlah: %{y}<extra></extra>",
                )
            )
            fig_res.add_vline(x=0, line=dict(color=PLOT_REF, dash="dash", width=2))
            base_layout(fig_res, height=390)
            fig_res.update_layout(bargap=0.06)
            tickvals, ticktext = signed_price_ticks(float(res.min()), float(res.max()))
            fig_res.update_xaxes(
                title=None,
                tickvals=tickvals,
                ticktext=ticktext,
                range=[float(res.min()) * 1.08, float(res.max()) * 1.08],
            )
            fig_res.update_yaxes(title=None, rangemode="tozero")
            st.plotly_chart(fig_res, theme="streamlit", config=PLOT_CONFIG, key="residual_hist")
            extreme = tdf.loc[tdf["residual"].abs().idxmax()]
            extreme_name = textwrap.shorten(str(extreme["name"]), width=34, placeholder="…")
            st.markdown(
                f'<div class="chart-footnote">Residual paling ekstrem: <b>{inr(extreme["residual"])}</b> — '
                f"{html.escape(extreme_name)} (aktual {inr(extreme['selling_price'])}, prediksi {inr(extreme['pred_rf'])}).</div>",
                unsafe_allow_html=True,
            )

    # --- Galat per rentang harga ---
    with chart_card(
        "bucket",
        "Rata-rata Galat Absolut (MAE) per Rentang Harga",
        "Dihitung dari data uji berdasarkan harga aktual. Batang merah = rentang dengan galat terbesar.",
        info_key="bucket_mae",
    ):
        bucket_colors = [PLOT_RED if idx == worst_idx else PLOT_MUTED_BAR for idx in bs.index]
        fig_bucket = go.Figure(
            go.Bar(
                x=bs["bucket"].astype(str),
                y=bs["MAE"],
                marker=dict(color=bucket_colors),
                text=[inr(v) for v in bs["MAE"]],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=11.5),
                customdata=np.column_stack(
                    [
                        bs["Jumlah"].astype(int),
                        [inr(v) for v in bs["MAE"]],
                        [inr(v) for v in bs["RMSE"]],
                        [inr(v) for v in bs["Median"]],
                    ]
                ),
                hovertemplate="<b>Rentang %{x}</b><br>Jumlah: %{customdata[0]} mobil<br>MAE: %{customdata[1]}"
                "<br>RMSE: %{customdata[2]}<br>Median harga: %{customdata[3]}<extra></extra>",
            )
        )
        base_layout(fig_bucket, height=320)
        set_price_ticks(fig_bucket, "y", float(bs["MAE"].max()), pad=1.28)
        fig_bucket.update_xaxes(title=None)
        fig_bucket.update_yaxes(title=None)
        st.plotly_chart(fig_bucket, theme="streamlit", config=PLOT_CONFIG, key="bucket_mae")

        ratio_overall = float(worst["MAE"]) / m_rf["MAE"]
        ratio_best = float(worst["MAE"]) / float(best["MAE"])
        st.markdown(
            '<div class="analyst-note">'
            f"<b>Galat terbesar ada di rentang {html.escape(str(worst['bucket']))}:</b> MAE {inr(worst['MAE'])} "
            f"dari {int(worst['Jumlah'])} mobil uji — sekitar <b>{dec_id(ratio_overall, 1)}×</b> MAE keseluruhan model "
            f"({inr(m_rf['MAE'])}) dan <b>{dec_id(ratio_best, 1)}×</b> galat rentang {html.escape(str(best['bucket']))}. "
            "Penyebab yang paling mungkin: data mobil mewah sedikit dan fitur seperti kapasitas mesin (CC) atau varian "
            "belum tersedia, sehingga model cenderung <i>underpredict</i> di segmen ini."
            "</div>",
            unsafe_allow_html=True,
        )

    # --- 5 galat terbesar + unduh evaluasi ---
    with chart_card(
        "errors",
        "5 Galat Prediksi Terbesar (Data Uji)",
        "Baris dengan selisih terbesar antara harga aktual dan prediksi. Bisa dipakai untuk analisis kegagalan model (M2).",
        info_key="errors",
    ):
        st.dataframe(
            errors_frame(tdf),
            hide_index=True,
            width="stretch",
            height="content",
            column_config={
                "#": st.column_config.NumberColumn("#", alignment="right", width="small"),
                "Mobil": st.column_config.TextColumn("Mobil"),
                "Harga aktual": st.column_config.TextColumn("Harga aktual", alignment="right"),
                "Prediksi": st.column_config.TextColumn("Prediksi", alignment="right"),
                "Selisih": st.column_config.TextColumn("Selisih", alignment="right"),
            },
        )
        dl_l, dl_r = st.columns([3, 1.05], vertical_alignment="center", gap="small")
        with dl_l:
            st.caption(
                f"CSV memuat {art['n_test']} baris data uji beserta prediksi LR & RF, residual, dan rentang harga."
            )
        with dl_r:
            st.download_button(
                "Unduh evaluasi CSV",
                data=evaluation_csv(tdf),
                file_name="evaluasi_model_uji.csv",
                mime="text/csv",
                icon=":material/download:",
                on_click="ignore",
                width="stretch",
            )


# =============================================================================
# 8. HALAMAN 4 — KALKULATOR HARGA
# =============================================================================
def render_calculator_page() -> None:
    rf_model = art["rf"]
    mae = art["metrics"]["rf"]["MAE"]
    page_header(
        "Kalkulator Harga",
        "Estimasi harga wajar dari spesifikasi mobil. Memakai model Random Forest yang dievaluasi di halaman "
        "<b>Aktual vs Prediksi</b> dan seluruh data latih — tidak terpengaruh filter.",
        ":material/calculate:",
        link_page=eval_page,
        link_label="Lihat Evaluasi Model",
        link_icon=":material/fact_check:",
    )

    in_col, out_col = st.columns([2, 3], gap="medium")

    with in_col:
        with st.container(border=True):
            chart_head("Spesifikasi Mobil", "Ubah isian di bawah — hasil di kanan langsung diperbarui.")
            brand = st.selectbox(
                "Merek", brand_options, index=default_index(brand_options, "Maruti"), key="calc_brand"
            )
            year = st.slider("Tahun produksi", year_min, year_max, 2016, key="calc_year")
            km_driven = st.number_input(
                "Jarak tempuh (km)", min_value=0, max_value=600_000, value=45_000, step=5_000, key="calc_km"
            )
            c1, c2 = st.columns(2, gap="small")
            fuel = c1.selectbox(
                "Bahan bakar", fuel_options, index=default_index(fuel_options, "Petrol"), key="calc_fuel"
            )
            transmission = c2.selectbox(
                "Transmisi", trans_options, index=default_index(trans_options, "Manual"), key="calc_trans"
            )
            c3, c4 = st.columns(2, gap="small")
            seller_type = c3.selectbox(
                "Jenis penjual", seller_options, index=default_index(seller_options, "Individual"), key="calc_seller"
            )
            owner = c4.selectbox(
                "Riwayat pemilik", owner_options, index=default_index(owner_options, "First Owner"), key="calc_owner"
            )

    car_age = int(df["year"].max()) - year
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
    )[NUM_FEATURES + CAT_FEATURES]

    pred_price = float(rf_model.predict(input_df)[0])
    lower = max(0.0, pred_price - mae)
    upper = pred_price + mae

    warnings: list[str] = []
    brand_rows = df[df["brand"] == brand]
    brand_count = int(len(brand_rows))
    brand_median = float(brand_rows["selling_price"].median())
    if brand_count < 10:
        warnings.append(
            f"Merek **{brand}** hanya punya {brand_count} data di dataset, jadi estimasi untuk merek ini kurang andal."
        )
    if km_driven > art["train_km_max"]:
        warnings.append(
            f"Jarak tempuh {km_driven:,.0f} km di atas jarak tempuh maksimum data latih ".replace(",", ".")
            + f"({art['train_km_max']:,} km). Estimasi bisa meleset.".replace(",", ".")
        )
    if pred_price > float(df["selling_price"].max()) or pred_price < float(df["selling_price"].min()):
        warnings.append("Hasil estimasi berada di luar rentang harga pada data — perlakukan sebagai perkiraan kasar.")
    if pred_price > 1_000_000 and brand not in ("Maruti", "Hyundai", "Tata", "Mahindra"):
        warnings.append(
            "Segmen harga tinggi: berdasarkan analisis galat, model cenderung *underpredict* pada mobil mewah "
            "(galat terbesar ada di rentang > ₹1 jt)."
        )

    with out_col:
        market_min = float(df["selling_price"].min())
        market_max = float(df["selling_price"].max())
        scale_max = max(market_max, upper) * 1.04

        def _pct(value: float) -> float:
            return float(min(100.0, max(0.0, value / scale_max * 100.0)))

        band_left = _pct(lower)
        band_width = max(_pct(upper) - band_left, 0.8)
        marker_left = _pct(pred_price)
        range_aria = f"Batas bawah {inr(lower)}, estimasi {inr(pred_price)}, batas atas {inr(upper)}."

        st.markdown(
            f'<div class="result-card">'
            '<div class="result-label">Estimasi harga wajar</div>'
            f'<div class="result-price">{inr(pred_price)}</div>'
            '<div class="result-sub">Rentang wajar (estimasi ± MAE data uji):</div>'
            f'<div class="result-range"><span>{inr(lower)}</span><span class="dash">–</span><span>{inr(upper)}</span></div>'
            f'<div class="range-track" role="img" aria-label="{html.escape(range_aria)}">'
            f'<div class="range-band" style="left:{band_left:.2f}%;width:{band_width:.2f}%"></div>'
            f'<div class="range-marker" style="left:{marker_left:.2f}%"></div>'
            "</div>"
            '<div class="range-labels"><span>Rentang wajar &plusmn;MAE</span>'
            f"<span>Pasar: {inr(market_min)} – {inr(market_max)}</span></div>"
            f'<div class="result-foot">Model Random Forest &middot; MAE data uji {inr(mae)} &middot; '
            "rentang menunjukkan ketidakpastian rata-rata, bukan harga pasti.</div>"
            "</div>",
            unsafe_allow_html=True,
        )

        for message in warnings:
            st.warning(message)

        pct_diff = (pred_price - brand_median) / brand_median * 100 if brand_median else 0.0
        if abs(pct_diff) < 1:
            diff_text = "Estimasi ini sekitar sama dengan median merek."
        else:
            posisi = "di atas" if pct_diff > 0 else "di bawah"
            diff_text = f"Estimasi ini <b>{dec_id(abs(pct_diff), 1)}% {posisi}</b> median merek."

        with st.container(border=True):
            st.markdown(
                f'<div class="note-eyebrow">Konteks merek {html.escape(brand)}</div>'
                f'<div class="mini-text">Median harga {html.escape(brand)}: <b>{inr(brand_median)}</b> dari {brand_count} mobil. '
                f"{diff_text}</div>",
                unsafe_allow_html=True,
            )

        candidates = brand_rows.copy()
        candidates["_score"] = (
            (candidates["year"] - year).abs() / 5 + (candidates["km_driven"] - km_driven).abs() / 50_000
        )
        similar = candidates.sort_values("_score").head(3)
        with st.container(border=True):
            chart_head(
                f"3 Mobil Termirip di Data ({brand})",
                "Merek sama, tahun dan jarak tempuh paling dekat dengan spesifikasi input.",
            )
            st.dataframe(
                similar_frame(similar),
                hide_index=True,
                width="stretch",
                height="content",
                column_config={
                    "Mobil": st.column_config.TextColumn("Mobil"),
                    "Tahun": st.column_config.NumberColumn("Tahun", alignment="right", width="small"),
                    "Jarak tempuh (km)": st.column_config.TextColumn("Jarak tempuh (km)", alignment="right"),
                    "Transmisi": st.column_config.TextColumn("Transmisi"),
                    "Harga": st.column_config.TextColumn("Harga", alignment="right"),
                },
            )


# =============================================================================
# 9. NAVIGASI, LOGO, SIDEBAR & EKSEKUSI
# =============================================================================
dist_page = st.Page(
    render_distribution_page,
    title="Sebaran Harga",
    icon=":material/bar_chart:",
    url_path="sebaran-harga",
    default=True,
)
factor_page = st.Page(
    render_factors_page,
    title="Faktor Penentu",
    icon=":material/query_stats:",
    url_path="faktor-penentu",
)
eval_page = st.Page(
    render_model_page,
    title="Aktual vs Prediksi",
    icon=":material/fact_check:",
    url_path="aktual-vs-prediksi",
)
calc_page = st.Page(
    render_calculator_page,
    title="Kalkulator Harga",
    icon=":material/calculate:",
    url_path="kalkulator",
)

if LOGO_PATH.exists():
    st.logo(
        str(LOGO_PATH),
        icon_image=str(ICON_PATH) if ICON_PATH.exists() else None,
        size="large",
    )

pg = st.navigation(
    {
        "Analisis": [dist_page, factor_page, eval_page],
        "Alat": [calc_page],
    },
    position="sidebar",
)
pg.run()


def render_sidebar_info() -> None:
    """Panel informasi data di bawah navigasi sidebar (global untuk semua halaman)."""
    with st.sidebar:
        st.markdown(
            '<div class="side-panel">'
            '<div class="side-title">Tentang data</div>'
            f'<div class="side-row"><span>Baris awal</span><b>{n_raw}</b></div>'
            f'<div class="side-row"><span>Duplikat dibuang</span><b>{n_raw - len(df)}</b></div>'
            f'<div class="side-row"><span>Data bersih</span><b>{len(df)}</b></div>'
            f'<div class="side-row"><span>Merek</span><b>{df["brand"].nunique()}</b></div>'
            f'<div class="side-row"><span>Tahun</span><b>{year_min}–{year_max}</b></div>'
            f'<div class="side-row"><span>Harga terendah</span><b>{inr(df["selling_price"].min())}</b></div>'
            f'<div class="side-row"><span>Harga tertinggi</span><b>{inr(df["selling_price"].max())}</b></div>'
            f'<div class="side-row"><span>Data latih / uji</span><b>{art["n_train"]} / {art["n_test"]}</b></div>'
            '<div class="side-note">Filter di kanan atas hanya berlaku untuk halaman <b>Sebaran Harga</b> dan '
            "<b>Faktor Penentu</b>. Halaman prediksi dan kalkulator memakai seluruh data.<br><br>"
            "Mini Project Sains Data · Kelompok 4 · Universitas Mercu Buana. Harga dalam Rupee India (INR).</div>"
            "</div>",
            unsafe_allow_html=True,
        )


render_sidebar_info()
