"""
Aplikasi Streamlit: Prediksi Produksi Padi Indonesia (2018-2023)
Tugas Besar Data Science - klasifikasi Produksi Tinggi vs Rendah.

Jalankan:  streamlit run app.py
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.ticker import FuncFormatter

import rice_core as rc

FOLDER = os.path.dirname(os.path.abspath(__file__))

URL_DATASET = "https://doi.org/10.21227/xqkt-z292"
URL_JURNAL = "https://doi.org/10.1109/ACCESS.2024.3478738"

# Palet warna pertanian
HIJAU_TUA = "#2F5D3A"
HIJAU_DAUN = "#5B8C3E"
HIJAU_MUDA = "#A8C66C"
EMAS_PADI = "#E3B23C"
TANAH = "#8A6A3B"
KREM = "#FFFDF5"
FIG_BG = "#FFFDF5"

MENU = [
    "🏠 Beranda",
    "🔍 Tahap 1 · Pemahaman Data",
    "🧹 Tahap 2 · Preprocessing",
    "⚖️ Tahap 3 · Perbandingan Model",
    "🎛️ Tahap 4 · Optimasi Model",
    "🌿 Tahap 5 · Interpretasi",
    "📦 Tahap 6 · Simulasi Prediksi",
    "📌 Kesimpulan",
]

TAHAP_INFO = [
    (1, "🔍", "Pemahaman Data (EDA)", "Struktur data, statistik, visualisasi, dan distribusi kelas target."),
    (2, "🧹", "Preprocessing", "Buang kolom Year, one-hot Province, split 80:20, dan standarisasi."),
    (3, "⚖️", "Perbandingan Multi-Model", "Empat algoritma dibandingkan dan keseimbangan kelas dicek (SMOTE)."),
    (4, "🎛️", "Optimasi Model", "GridSearchCV dan threshold tuning dengan prioritas Recall."),
    (5, "🌿", "Interpretasi & Rekomendasi", "Fitur paling berpengaruh serta rekomendasi bisnis."),
    (6, "📦", "Simpan Model & Simulasi", "Model .joblib dan prediksi untuk data baru."),
]

HERO_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1200 300' preserveAspectRatio='none'>"
    "<defs><linearGradient id='g' x1='0' y1='0' x2='0' y2='1'>"
    "<stop offset='0' stop-color='%23FFE7A0'/><stop offset='1' stop-color='%23FBF1CF'/></linearGradient></defs>"
    "<rect width='1200' height='300' fill='url(%23g)'/>"
    "<circle cx='1030' cy='72' r='44' fill='%23F4C84A' opacity='.92'/>"
    "<path d='M0 205 Q150 165 300 200 T600 190 T900 205 T1200 180 L1200 300 L0 300Z' fill='%23B7D07A'/>"
    "<path d='M0 238 Q200 203 400 236 T800 230 T1200 222 L1200 300 L0 300Z' fill='%2378A94A'/>"
    "<path d='M0 270 Q250 245 500 268 T1000 262 T1200 256 L1200 300 L0 300Z' fill='%23467B34'/>"
    "</svg>"
)

CSS = """
<style>
.stApp {background: linear-gradient(180deg, #FBF6E9 0%, #F6EFD6 100%); color-scheme: light; color: #2F3B2A;}
h1, h2, h3, h4 {font-family: Georgia, 'Times New Roman', serif !important; color: #2F5D3A;}
.stApp p, .stApp li, .stApp label {color: #2F3B2A;}
.stApp code {color: #2F5D3A; background: #EFE8C8;}
section[data-testid="stSidebar"] {background: linear-gradient(180deg, #2F5D3A 0%, #3F7A47 62%, #4E7A3C 100%);}
section[data-testid="stSidebar"] * {color: #FFF9E3;}
section[data-testid="stSidebar"] a {color: #FFE08A !important;}
.sidebar-brand {font-family: Georgia, serif; font-size: 1.35rem; font-weight: 700; margin-bottom: .1rem;}
.sidebar-sub {font-size: .82rem; opacity: .85; margin-bottom: 1rem;}
.hero {background-image: url("data:image/svg+xml;utf8,__SVG__"); background-size: cover; background-position: center bottom;
  border-radius: 20px; padding: clamp(20px, 4vw, 34px) clamp(18px, 4vw, 38px) clamp(70px, 12vw, 96px);
  margin-bottom: 22px; border: 1px solid #E6D9A8; box-shadow: 0 6px 18px rgba(107,79,42,.15);}
.hero .kicker {display: inline-block; background: #2F5D3A; color: #FFF3C4; border-radius: 999px; padding: 4px 14px;
  font-size: .78rem; letter-spacing: .08em; font-weight: 700;}
.hero h1 {margin: .55rem 0 .2rem 0; font-size: clamp(1.6rem, 3.4vw, 2.35rem); line-height: 1.15;}
.hero p {color: #4B5A3C; max-width: 760px; font-size: 1.02rem; margin: 0;}
.tahap-head {border-left: 8px solid #E3B23C; background: #FFFDF5; border-radius: 12px; padding: 14px 20px; margin-bottom: 18px;
  box-shadow: 0 2px 8px rgba(107,79,42,.08);}
.tahap-head .badge {background: #E3B23C; color: #3B2A0B; border-radius: 999px; padding: 3px 12px; font-size: .75rem; font-weight: 800; letter-spacing: .06em;}
.tahap-head h2 {margin: .35rem 0 .1rem 0; font-size: 1.6rem;}
.tahap-head p {margin: 0; color: #4B5A3C;}
.card-grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 14px; margin: 10px 0 18px 0;}
.card {background: #FFFDF5; border: 1px solid #E6D9A8; border-top: 5px solid #5B8C3E; border-radius: 14px; padding: 14px 16px;
  box-shadow: 0 2px 8px rgba(107,79,42,.08); transition: transform .18s ease, box-shadow .18s ease;}
.card .ikon {font-size: 1.5rem;}
.card h4 {margin: .2rem 0 .25rem 0; font-size: 1.05rem;}
.card p {margin: 0; font-size: .9rem; color: #4B5A3C;}
.card .no {float: right; color: #A16207; font-weight: 800; font-family: Georgia, serif; font-size: 1.4rem;}
.callout {border-radius: 12px; padding: 12px 16px; margin: 10px 0 14px 0; border-left: 6px solid #E3B23C; background: #FFF6D6; color: #3F3A22;}
.callout.good {border-left-color: #5B8C3E; background: #EAF3D8;}
.callout.warn {border-left-color: #C9772B; background: #FCE9D2;}
div[data-testid="stMetric"] {background: #FFFDF5; border: 1px solid #E6D9A8; border-left: 6px solid #E3B23C; padding: 10px 14px;
  border-radius: 12px; box-shadow: 0 2px 6px rgba(107,79,42,.08);}
.stButton > button, div[data-testid="stFormSubmitButton"] > button, .stDownloadButton > button {
  background: #4A7A32; color: #FFFFFF; border: none; border-radius: 999px; padding: .45rem 1.4rem; font-weight: 700;}
.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover, .stDownloadButton > button:hover {background: #2F5D3A; color: #FFFFFF;}
.hasil {border-radius: 16px; padding: 18px 22px; margin: 8px 0 10px 0; font-family: Georgia, serif; font-size: 1.5rem; font-weight: 700;}
.hasil small {display: block; font-family: sans-serif; font-size: .9rem; font-weight: 400; margin-top: 4px;}
.hasil.tinggi {background: #E3F1CC; border: 2px solid #5B8C3E; color: #2F5D3A;}
.hasil.rendah {background: #FCE9D2; border: 2px solid #C9772B; color: #7A4410;}
.meter {position: relative; height: 22px; border-radius: 999px; background: #EFE6C8; border: 1px solid #D9CB96; overflow: visible; margin: 14px 0 6px 0;}
.meter-fill {height: 100%; border-radius: 999px; background: linear-gradient(90deg, #A8C66C, #5B8C3E);}
.meter-th {position: absolute; top: -6px; width: 3px; height: 34px; background: #8A6A3B;}
.meter-lbl {display: flex; justify-content: space-between; font-size: .8rem; color: #4B5A3C;}
.footer-note {text-align: center; color: #7A6A44; font-size: .82rem; margin-top: 26px;}
div[data-testid="stMetricLabel"], div[data-testid="stMetricLabel"] * {color: #4B5A3C;}
div[data-testid="stMetricValue"] {color: #2F5D3A;}
.block-container {max-width: 1180px; padding-top: 2.2rem;}
.card:hover {transform: translateY(-2px); box-shadow: 0 6px 16px rgba(107,79,42,.16);}
@media (prefers-reduced-motion: reduce) {
  .card, .card:hover {transition: none; transform: none;}
}
.stApp :focus-visible {outline: 2px solid #2F5D3A; outline-offset: 2px;}
.stTabs [data-baseweb="tab-highlight"] {background-color: #5B8C3E;}
.stTabs [aria-selected="true"] {color: #2F5D3A;}
section[data-testid="stSidebar"] div[role="radiogroup"] label {
  border-radius: 10px; padding: 5px 10px; transition: background .15s ease;}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {background: rgba(255,255,255,.10);}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
  background: rgba(255,255,255,.16); box-shadow: inset 3px 0 0 #FFE08A;}
</style>
""".replace("__SVG__", HERO_SVG)


# ==========================================================================
# Utilitas tampilan
# ==========================================================================
def d(x: float, n: int = 2) -> str:
    """Format angka desimal gaya Indonesia (koma)."""
    return f"{x:.{n}f}".replace(".", ",")


def html(isi: str) -> None:
    st.markdown(isi, unsafe_allow_html=True)


def header_tahap(nomor, judul: str, deskripsi: str) -> None:
    label = f"TAHAP {nomor}" if isinstance(nomor, int) else str(nomor)
    html(f'<div class="tahap-head"><span class="badge">{label}</span>'
         f'<h2>{judul}</h2><p>{deskripsi}</p></div>')


def callout(isi: str, jenis: str = "") -> None:
    html(f'<div class="callout {jenis}">{isi}</div>')


def fig_baru(w: float = 6.2, h: float = 3.6):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(FIG_BG)
    ax.set_facecolor(FIG_BG)
    for sisi in ("top", "right"):
        ax.spines[sisi].set_visible(False)
    ax.grid(axis="y", color="#E6DDB8", linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def tampil(fig) -> None:
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def fmt_juta(nilai, _pos=None) -> str:
    return f"{nilai / 1e6:.1f} jt"


# ==========================================================================
# Grafik
# ==========================================================================
def grafik_tahun(df: pd.DataFrame):
    fig, ax = fig_baru(5.6, 3.4)
    jumlah = df["Year"].value_counts().sort_index()
    ax.bar(jumlah.index.astype(str), jumlah.values, color=HIJAU_DAUN)
    ax.set_title("Jumlah Data per Tahun", color=HIJAU_TUA)
    ax.set_xlabel("Tahun")
    ax.set_ylabel("Jumlah data")
    return fig


def grafik_hist(seri: pd.Series, judul: str, warna: str):
    fig, ax = fig_baru(5.6, 3.4)
    ax.hist(seri, bins=20, color=warna, edgecolor="#FFFDF5")
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_juta))
    ax.set_title(judul, color=HIJAU_TUA)
    ax.set_ylabel("Frekuensi")
    return fig


def grafik_box(df: pd.DataFrame, n: int):
    top = df.groupby("Province")["Production"].sum().nlargest(n).index.tolist()
    fig, ax = fig_baru(5.8, 3.6)
    data = [df.loc[df["Province"] == p, "Production"].values for p in top]
    kotak = ax.boxplot(data, patch_artist=True, widths=0.55)
    warna = [HIJAU_DAUN, EMAS_PADI, HIJAU_MUDA, TANAH, HIJAU_TUA]
    for i, patch in enumerate(kotak["boxes"]):
        patch.set_facecolor(warna[i % len(warna)])
        patch.set_alpha(0.85)
    for med in kotak["medians"]:
        med.set_color("#3B2A0B")
    ax.set_xticks(range(1, len(top) + 1))
    ax.set_xticklabels(top, rotation=15)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_juta))
    ax.set_title(f"Produksi di {n} Provinsi Terbesar", color=HIJAU_TUA)
    return fig


def grafik_scatter(df: pd.DataFrame):
    fig, ax = fig_baru(5.8, 3.6)
    tinggi = df["Production"] > df["Production"].median()
    ax.scatter(df.loc[~tinggi, "Harvested Area"], df.loc[~tinggi, "Production"],
               s=22, color=TANAH, alpha=0.75, label="Rendah")
    ax.scatter(df.loc[tinggi, "Harvested Area"], df.loc[tinggi, "Production"],
               s=22, color=HIJAU_DAUN, alpha=0.8, label="Tinggi")
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_juta))
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_juta))
    ax.set_xlabel("Luas panen (ha)")
    ax.set_ylabel("Produksi (ton)")
    ax.set_title("Luas Panen vs Produksi", color=HIJAU_TUA)
    ax.legend(frameon=False)
    return fig


def grafik_korelasi(df: pd.DataFrame):
    kolom = ["Harvested Area", "Rainfall", "Humidity", "Temperature", "Production"]
    kor = df[kolom].corr()
    fig, ax = fig_baru(5.8, 3.9)
    ax.grid(False)
    gambar = ax.imshow(kor.values, cmap="YlGn", vmin=-1, vmax=1)
    ax.set_xticks(range(len(kolom)))
    ax.set_yticks(range(len(kolom)))
    ax.set_xticklabels(kolom, rotation=30, ha="right", fontsize=8)
    ax.set_yticklabels(kolom, fontsize=8)
    for i in range(len(kolom)):
        for j in range(len(kolom)):
            ax.text(j, i, f"{kor.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="#FFFFFF" if kor.values[i, j] > 0.55 else "#1F2D1F")
    ax.set_title("Korelasi Antar Variabel Numerik", color=HIJAU_TUA)
    fig.colorbar(gambar, ax=ax, fraction=0.046)
    return fig


def grafik_kelas(jumlah: pd.Series, judul: str):
    fig, ax = fig_baru(4.2, 3.2)
    ax.bar(["Rendah (0)", "Tinggi (1)"], [jumlah.get(0, 0), jumlah.get(1, 0)],
           color=[TANAH, HIJAU_DAUN])
    for i, v in enumerate([jumlah.get(0, 0), jumlah.get(1, 0)]):
        ax.text(i, v, str(int(v)), ha="center", va="bottom", fontweight="bold", color="#3B2A0B")
    ax.set_title(judul, color=HIJAU_TUA)
    ax.set_ylabel("Jumlah data")
    return fig


def grafik_grup(tabel: pd.DataFrame, kolom_a: str, kolom_b: str, judul: str):
    fig, ax = fig_baru(6.4, 3.6)
    x = np.arange(len(tabel))
    lebar = 0.38
    ax.bar(x - lebar / 2, tabel[kolom_a], lebar, color=EMAS_PADI, label=kolom_a)
    ax.bar(x + lebar / 2, tabel[kolom_b], lebar, color=HIJAU_DAUN, label=kolom_b)
    ax.set_xticks(x)
    ax.set_xticklabels(tabel["Algoritma"], rotation=12, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title(judul, color=HIJAU_TUA)
    ax.legend(frameon=False, loc="lower right")
    return fig


def grafik_roc(h: rc.Hasil):
    fig, ax = fig_baru(5.8, 4.4)
    warna = [HIJAU_TUA, EMAS_PADI, HIJAU_MUDA, TANAH]
    for i, (nama, (fpr, tpr, auc)) in enumerate(h.roc.items()):
        ax.plot(fpr, tpr, lw=2, color=warna[i % len(warna)], label=f"{nama} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#B5483A", label="Tebakan acak")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Kurva ROC Model Setelah Tuning (data uji)", color=HIJAU_TUA)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    return fig


def grafik_cm(cm: np.ndarray, judul: str):
    fig, ax = fig_baru(4.0, 3.5)
    ax.grid(False)
    ax.imshow(cm, cmap="YlGn")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Rendah", "Tinggi"])
    ax.set_yticklabels(["Rendah", "Tinggi"])
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=15,
                    fontweight="bold", color="#1F2D1F")
    ax.set_title(judul, color=HIJAU_TUA)
    return fig


def grafik_threshold(y_true, prob, th_pilihan: float):
    ths = np.arange(0.20, 0.801, 0.05)
    rec = [rc.metrik_threshold(y_true, prob, t)["recall"] for t in ths]
    pre = [rc.metrik_threshold(y_true, prob, t)["precision"] for t in ths]
    fig, ax = fig_baru(5.8, 3.5)
    ax.plot(ths, rec, "-o", color=HIJAU_DAUN, label="Recall (Tinggi)")
    ax.plot(ths, pre, "-o", color=EMAS_PADI, label="Precision (Tinggi)")
    ax.axvline(th_pilihan, color=TANAH, linestyle="--", label=f"Threshold {th_pilihan:.2f}")
    ax.set_xlabel("Threshold")
    ax.set_ylim(0, 1.05)
    ax.set_title("Recall vs Precision pada Data Uji", color=HIJAU_TUA)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    return fig


def grafik_fitur(tabel: pd.DataFrame, jenis: str):
    top = tabel.head(10).iloc[::-1]
    fig, ax = fig_baru(6.2, 4.0)
    warna = [EMAS_PADI if f == "Harvested Area" else HIJAU_DAUN for f in top["Fitur"]]
    ax.barh(top["Fitur"], top["Pengaruh"], color=warna)
    ax.set_xlabel(jenis)
    ax.set_title("10 Fitur Paling Berpengaruh", color=HIJAU_TUA)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#E6DDB8", linewidth=0.8)
    return fig


# ==========================================================================
# Pemuatan data & model (di-cache)
# ==========================================================================
@st.cache_data(show_spinner=False)
def _baca_csv(path: str) -> pd.DataFrame:
    return rc.baca_data(path)


@st.cache_resource(show_spinner="🌾 Menyiapkan data dan melatih model (sekitar 10 detik)...")
def _hitung(_df: pd.DataFrame, kunci: tuple):
    return rc.hitung_semua(_df)


@st.cache_resource(show_spinner=False)
def _model_tersimpan(folder: str):
    return rc.muat_model_tersimpan(folder)


def muat_dataset() -> pd.DataFrame:
    path = rc.cari_file_data(FOLDER)
    if path:
        return _baca_csv(path)
    st.warning(f"File dataset `{rc.DATA_FILE}` tidak ditemukan di folder aplikasi. "
               "Letakkan file itu di folder yang sama dengan app.py, atau unggah di bawah ini.")
    unggahan = st.file_uploader("Unggah dataset CSV", type="csv")
    if unggahan is None:
        st.stop()
    try:
        return rc.baca_data(unggahan)
    except Exception as err:  # noqa: BLE001
        st.error(f"CSV tidak dapat dibaca: {err}")
        st.stop()


def model_aktif(h: rc.Hasil):
    """Memakai model .joblib dari notebook bila ada; jika tidak, model hasil latih aplikasi."""
    tersimpan = _model_tersimpan(FOLDER)
    if tersimpan:
        return tersimpan[0], tersimpan[1], "joblib"
    return h.model_final, h.scaler, "latih"


# ==========================================================================
# Halaman
# ==========================================================================
def halaman_beranda(df: pd.DataFrame, h: rc.Hasil) -> None:
    html('<div class="hero"><span class="kicker">TUGAS BESAR DATA SCIENCE</span>'
         '<h1>🌾 Prediksi Produksi Padi Indonesia</h1>'
         '<p>Klasifikasi tingkat produksi padi (Tinggi vs Rendah) pada 34 provinsi tahun 2018–2023 '
         'untuk membantu perencanaan stok pangan dan distribusi.</p></div>')

    baris = h.tabel_tuning.iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Jumlah data", f"{len(df)} baris")
    k2.metric("Provinsi", f"{df['Province'].nunique()}")
    k3.metric("Periode", f"{int(df['Year'].min())}–{int(df['Year'].max())}")
    k4.metric("Model final", h.nama_terbaik)
    k5, k6, k7, k8 = st.columns(4)
    m_final = rc.metrik_threshold(h.y_test_class, h.prob_uji, rc.THRESHOLD_FINAL)
    k5.metric("AUC cross-validation", f"{baris['AUC CV']:.4f}")
    k6.metric("Threshold keputusan", f"{rc.THRESHOLD_FINAL:.2f}")
    k7.metric("Recall kelas Tinggi (uji)", f"{m_final['recall']:.2f}")
    k8.metric("Precision kelas Tinggi (uji)", f"{m_final['precision']:.2f}")

    st.subheader("Alur 6 tahap")
    kartu = "".join(
        f'<div class="card"><span class="no">{n}</span><div class="ikon">{ikon}</div>'
        f'<h4>Tahap {n} · {judul}</h4><p>{isi}</p></div>'
        for n, ikon, judul, isi in TAHAP_INFO)
    html(f'<div class="card-grid">{kartu}</div>')

    st.subheader("Latar belakang & tujuan")
    st.write(
        "Produksi padi sangat menentukan ketahanan pangan nasional. Aplikasi ini memetakan provinsi "
        "yang berpotensi memiliki produksi **tinggi** atau **rendah** dari luas panen, curah hujan, "
        "kelembapan, suhu, dan provinsi. Hasilnya dipakai sebagai alat penyaring awal untuk "
        "perencanaan stok dan distribusi pangan.")
    callout("<b>Target klasifikasi.</b> <code>Production</code> aslinya numerik (ton). Agar sesuai "
            "ketentuan tugas, produksi dikelompokkan dengan <b>median data latih</b>: kelas 1 = "
            "Produksi Tinggi (di atas median), kelas 0 = Produksi Rendah.")

    st.subheader("Sumber data & referensi")
    st.markdown(f"- **Dataset:** [{URL_DATASET}]({URL_DATASET})\n"
                f"- **Jurnal referensi:** [{URL_JURNAL}]({URL_JURNAL})")
    st.caption("Gunakan menu di samping kiri untuk menelusuri tiap tahap, dari EDA sampai simulasi prediksi.")


def halaman_tahap1(df: pd.DataFrame) -> None:
    header_tahap(1, "Pemahaman Data (EDA)",
                 "Mengenal sumber, struktur, kualitas data, dan distribusi kelas target.")
    t_data, t_stat, t_vis, t_target = st.tabs(["📋 Data", "📊 Statistik", "📈 Visualisasi", "🎯 Target"])

    with t_data:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Baris", df.shape[0])
        c2.metric("Kolom", df.shape[1])
        c3.metric("Missing value", int(df.isna().sum().sum()))
        c4.metric("Data duplikat", int(df.duplicated().sum()))
        f1, f2 = st.columns(2)
        pilih_prov = f1.selectbox("Filter provinsi", ["Semua provinsi"] + sorted(df["Province"].unique()))
        pilih_tahun = f2.selectbox("Filter tahun", ["Semua tahun"] + sorted(df["Year"].unique().tolist()))
        tampilan = df
        if pilih_prov != "Semua provinsi":
            tampilan = tampilan[tampilan["Province"] == pilih_prov]
        if pilih_tahun != "Semua tahun":
            tampilan = tampilan[tampilan["Year"] == pilih_tahun]
        st.dataframe(tampilan, hide_index=True)
        st.markdown("**Tipe data dan kelengkapan kolom**")
        info = pd.DataFrame({"Kolom": df.columns, "Tipe": [str(t) for t in df.dtypes],
                             "Missing": df.isna().sum().values, "Nilai unik": df.nunique().values})
        st.dataframe(info, hide_index=True)
        callout("Dataset terdiri dari 34 provinsi × 6 tahun, tanpa nilai kosong, tanpa data duplikat, "
                "dan tanpa kolom ID yang perlu dibuang.", "good")

    with t_stat:
        st.markdown("**Statistik deskriptif**")
        st.dataframe(df.describe().round(2))
        st.markdown("**Jumlah data per provinsi (6 teratas)**")
        st.dataframe(df["Province"].value_counts().head(6).rename("Jumlah data"))

    with t_vis:
        a, b = st.columns(2)
        with a:
            tampil(grafik_tahun(df))
        with b:
            tampil(grafik_hist(df["Harvested Area"], "Sebaran Luas Panen (Harvested Area)", EMAS_PADI))
        a, b = st.columns(2)
        with a:
            tampil(grafik_hist(df["Production"], "Sebaran Produksi (Production)", HIJAU_DAUN))
        with b:
            n = st.slider("Jumlah provinsi dengan produksi terbesar", 3, 8, 3)
            tampil(grafik_box(df, n))
        a, b = st.columns(2)
        with a:
            tampil(grafik_scatter(df))
        with b:
            tampil(grafik_korelasi(df))
        callout("Sebaran luas panen dan produksi menceng ke kanan: sebagian besar provinsi bernilai kecil, "
                "sedangkan beberapa provinsi lumbung padi jauh lebih besar. Luas panen berkorelasi sangat "
                "kuat dengan produksi, sedangkan hujan, kelembapan, dan suhu berkorelasi lemah.")

    with t_target:
        median_all = df["Production"].median()
        pratinjau = (df["Production"] > median_all).astype(int).value_counts()
        a, b = st.columns([1, 1])
        with a:
            tampil(grafik_kelas(pratinjau, "Distribusi Kelas Target (pratinjau)"))
        with b:
            st.metric("Median produksi (seluruh data, pratinjau)", f"{median_all:,.0f} ton")
            callout("Kelas dibentuk dari median sehingga <b>seimbang</b> (tidak imbalanced). Pada tahap "
                    "modeling, median dihitung ulang dari <b>data latih saja</b> untuk mencegah data leakage.")


def halaman_tahap2(df: pd.DataFrame, h: rc.Hasil) -> None:
    header_tahap(2, "Pembersihan & Preprocessing Data",
                 "Menyiapkan fitur dan target tanpa kebocoran informasi dari data uji.")
    n_prov = df["Province"].nunique()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Data latih", len(h.x_train))
    c2.metric("Data uji", len(h.x_test))
    c3.metric("Fitur setelah encoding", h.x_train.shape[1])
    c4.metric("Median produksi (latih)", f"{h.median_train:,.0f} ton")

    langkah = [
        ("1", "Buang kolom <code>Year</code>", "Tahun tidak dipakai sebagai prediktor tingkat produksi."),
        ("2", "One-Hot Encoding <code>Province</code>",
         f"{n_prov} provinsi menjadi {n_prov - 1} kolom biner (<code>drop_first=True</code>)."),
        ("3", "Train-Test Split 80:20", f"{len(h.x_train)} data latih dan {len(h.x_test)} data uji (random_state=42)."),
        ("4", "Bentuk target kelas", "Median produksi dihitung dari data latih, lalu dipakai untuk data latih dan uji."),
        ("5", "Standarisasi (StandardScaler)", "Di-fit hanya pada data latih agar tidak terjadi data leakage."),
    ]
    kartu = "".join(f'<div class="card"><span class="no">{n}</span><h4>{j}</h4><p>{p}</p></div>'
                    for n, j, p in langkah)
    html(f'<div class="card-grid">{kartu}</div>')

    a, b = st.columns(2)
    with a:
        st.markdown("**Distribusi kelas data latih**")
        tampil(grafik_kelas(h.y_train_class.value_counts(), "Data latih"))
    with b:
        st.markdown("**Distribusi kelas data uji**")
        tampil(grafik_kelas(h.y_test_class.value_counts(), "Data uji"))

    st.markdown("**Sebelum vs sesudah standarisasi (5 baris pertama data latih)**")
    a, b = st.columns(2)
    with a:
        st.caption("Sebelum")
        st.dataframe(h.x_train_asli[rc.FITUR_NUMERIK].head(), hide_index=True)
    with b:
        st.caption("Sesudah")
        st.dataframe(h.x_train[rc.FITUR_NUMERIK].head().round(3), hide_index=True)
    callout("Luas panen bernilai ratusan ribu, sedangkan suhu hanya sekitar 28. Tanpa standarisasi, "
            "Logistic Regression dan KNN akan didominasi oleh fitur berskala besar.")

    with st.expander("Lihat kode preprocessing (ringkas)"):
        st.code(
            "df = df.drop(columns=['Year'])\n"
            "df_encoded = pd.get_dummies(df, drop_first=True)\n"
            "x = df_encoded.drop(columns=['Production']); y = df_encoded['Production']\n"
            "x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)\n\n"
            "median_production = y_train.median()          # dari DATA LATIH saja\n"
            "y_train_class = (y_train > median_production).astype(int)\n"
            "y_test_class = (y_test > median_production).astype(int)\n\n"
            "scaler = StandardScaler()\n"
            "x_train = pd.DataFrame(scaler.fit_transform(x_train), columns=x_train.columns, index=x_train.index)\n"
            "x_test = pd.DataFrame(scaler.transform(x_test), columns=x_test.columns, index=x_test.index)",
            language="python")


def halaman_tahap3(h: rc.Hasil) -> None:
    header_tahap(3, "Perbandingan Multi-Model & Penanganan Imbalanced Data",
                 "Empat algoritma dilatih dengan parameter default, lalu keseimbangan kelas dicek.")
    st.markdown("**Hasil perbandingan pada data uji**")
    a, b = st.columns([1, 1])
    with a:
        st.dataframe(h.tabel_dasar, hide_index=True)
    with b:
        tampil(grafik_grup(h.tabel_dasar, "Accuracy", "ROC-AUC", "Accuracy vs ROC-AUC (parameter default)"))
    terbaik = h.tabel_dasar.iloc[0]
    callout(f"Berdasarkan ROC-AUC data uji, <b>{terbaik['Algoritma']}</b> tertinggi "
            f"({d(terbaik['ROC-AUC'])}). Urutan menurut Accuracy bisa berbeda karena data uji hanya "
            f"{len(h.x_test)} baris: satu prediksi yang berubah menggeser akurasi sekitar "
            f"{d(100 / len(h.x_test), 1)} poin. Karena itu model final dipilih dari AUC cross-validation "
            "pada Tahap 4, bukan dari satu kali evaluasi pada data uji.")

    st.markdown("**Pengecekan keseimbangan kelas (SMOTE)**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Kelas minoritas (data latih)", f"{h.rasio_minor:.1%}")
    c2.metric("Batas dianggap imbalanced", f"< {rc.BATAS_IMBALANCED:.0%}")
    c3.metric("SMOTE diterapkan?", "Ya" if h.pakai_smote else "Tidak")
    if h.pakai_smote:
        callout("Kelas minoritas di bawah batas, sehingga SMOTE diterapkan hanya pada data latih.", "warn")
    else:
        callout("Kelas target <b>seimbang</b>, sehingga <b>SMOTE tidak diperlukan</b>. Resampling pada "
                "data yang sudah seimbang tidak memberi manfaat.", "good")


def halaman_tahap4(h: rc.Hasil) -> None:
    header_tahap(4, "Optimasi Model (Hyperparameter & Threshold Tuning)",
                 "GridSearchCV 5-fold dengan metrik ROC-AUC, lalu penyesuaian threshold probabilitas.")
    t_grid, t_roc, t_final, t_th = st.tabs(
        ["🔧 GridSearchCV", "📉 Kurva ROC", "🏆 Model Final", "🎚️ Threshold"])

    with t_grid:
        st.dataframe(h.tabel_tuning, hide_index=True)
        tampil(grafik_grup(h.tabel_tuning, "AUC CV", "AUC Test", "AUC Cross-Validation vs AUC Data Uji"))
        with st.expander("Grid parameter yang dicoba"):
            for nama, (_, grid) in rc.kandidat_tuning().items():
                st.markdown(f"**{nama}**")
                st.code(str(grid), language="python")

    with t_roc:
        tampil(grafik_roc(h))

    with t_final:
        baris = h.tabel_tuning.iloc[0]
        callout(f"Model final: <b>{h.nama_terbaik}</b> dengan {baris['Best Params']} dan AUC "
                f"cross-validation <b>{baris['AUC CV']:.4f}</b>. Pemilihan memakai AUC cross-validation "
                "pada data latih, bukan data uji, agar data uji tetap objektif.", "good")
        if len(h.tabel_tuning) > 1:
            lain = h.tabel_tuning.sort_values("AUC Test", ascending=False).iloc[0]
            if lain["Algoritma"] != h.nama_terbaik:
                st.caption(f"Catatan: pada data uji, {lain['Algoritma']} memiliki AUC lebih tinggi "
                           f"({lain['AUC Test']:.4f}), tetapi dengan {len(h.x_test)} data uji selisih ini "
                           "belum bermakna.")

    with t_th:
        st.write("Geser threshold untuk melihat pertukaran antara Recall dan Precision "
                 "kelas **Produksi Tinggi** pada data uji.")
        th = st.slider("Threshold probabilitas kelas Produksi Tinggi", 0.20, 0.80,
                       float(rc.THRESHOLD_FINAL), 0.05)
        m = rc.metrik_threshold(h.y_test_class, h.prob_uji, th)
        m0 = rc.metrik_threshold(h.y_test_class, h.prob_uji, 0.50)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Recall (Tinggi)", f"{m['recall']:.2f}", f"{m['recall'] - m0['recall']:+.2f} vs 0.50")
        c2.metric("Precision (Tinggi)", f"{m['precision']:.2f}", f"{m['precision'] - m0['precision']:+.2f} vs 0.50")
        c3.metric("F1", f"{m['f1']:.2f}", f"{m['f1'] - m0['f1']:+.2f} vs 0.50")
        c4.metric("Accuracy", f"{m['accuracy']:.2f}", f"{m['accuracy'] - m0['accuracy']:+.2f} vs 0.50")
        a, b = st.columns(2)
        with a:
            tampil(grafik_threshold(h.y_test_class, h.prob_uji, th))
        with b:
            tampil(grafik_cm(m["cm"], f"Confusion Matrix (threshold {th:.2f})"))

        a, b = st.columns(2)
        with a:
            st.markdown("**Data latih (cross-validation)** — dasar pemilihan threshold")
            st.dataframe(h.tabel_oof, hide_index=True)
        with b:
            st.markdown("**Data uji**")
            st.dataframe(h.tabel_uji, hide_index=True)
        r35 = h.tabel_oof[h.tabel_oof["Threshold"] == 0.35].iloc[0]
        r30 = h.tabel_oof[h.tabel_oof["Threshold"] == 0.30].iloc[0]
        callout(f"<b>Alasan memilih threshold {rc.THRESHOLD_FINAL:.2f}.</b> Prioritas metrik adalah "
                "<b>Recall kelas Produksi Tinggi</b>: provinsi berproduksi tinggi yang terlewat berarti "
                "potensi surplus tidak terpetakan. Pada data latih (cross-validation), threshold 0,35 "
                f"memberi Recall {d(r35['Recall'])} dengan Precision {d(r35['Precision'])}, sedangkan "
                f"menurunkannya ke 0,30 hanya menaikkan Recall ke {d(r30['Recall'])} dengan Precision "
                f"turun ke {d(r30['Precision'])}. Maka 0,35 dipilih sebagai titik tengah.")


def halaman_tahap5(h: rc.Hasil) -> None:
    header_tahap(5, "Interpretasi Model & Rekomendasi Bisnis",
                 "Faktor apa yang paling menentukan tingkat produksi padi menurut model.")
    jenis = "Koefisien" if hasattr(h.model_final, "coef_") else "Feature importance"
    a, b = st.columns([3, 2])
    with a:
        tampil(grafik_fitur(h.tabel_fitur, jenis))
    with b:
        tabel = h.tabel_fitur.head(10)[["Fitur", "Pengaruh"]].copy()
        tabel["Pengaruh"] = tabel["Pengaruh"].round(4)
        st.dataframe(tabel, hide_index=True)

    teratas = h.tabel_fitur.iloc[0]
    cuaca = h.tabel_fitur[h.tabel_fitur["Fitur"].isin(["Rainfall", "Humidity", "Temperature"])]
    prov = h.tabel_fitur[h.tabel_fitur["Fitur"].str.startswith("Province_")]
    callout(f"<b>{teratas['Fitur']}</b> paling berpengaruh (tingkat pengaruh {d(teratas['Pengaruh'])}). "
            f"Fitur cuaca jauh lebih kecil (tertinggi {d(cuaca['Pengaruh'].max())}), dan setiap provinsi hanya "
            f"berkontribusi di bawah {d(prov['Pengaruh'].max(), 3)}. Ini hubungan prediktif (bukan "
            "sebab-akibat), dan data cuaca berupa angka agregat per provinsi per tahun sehingga cukup kasar.")

    st.subheader("Rekomendasi bisnis")
    rekomendasi = [
        ("🌾", "Lindungi dan perluas luas panen",
         "Karena luas panen penentu utama, cegah alih fungsi lahan sawah, perbaiki irigasi, dan cetak sawah "
         "baru di provinsi berproduksi rendah. Pantau luas panen sebagai indikator dini produksi musim berikutnya."),
        ("🔎", "Pakai model sebagai penyaring awal",
         "Dengan threshold 0,35 model cenderung menangkap provinsi berproduksi tinggi, tetapi Precision-nya "
         "masih terbatas. Verifikasi provinsi yang probabilitasnya mendekati threshold dengan data lapangan "
         "sebelum menetapkan stok atau distribusi."),
        ("📊", "Lengkapi data untuk iterasi berikutnya",
         "Tambahkan produktivitas (ton/ha), irigasi, pupuk, varietas, curah hujan musiman, dan data tingkat "
         "kabupaten. Dataset saat ini hanya 204 baris dengan data cuaca yang kasar."),
    ]
    kartu = "".join(f'<div class="card"><div class="ikon">{i}</div><h4>{j}</h4><p>{p}</p></div>'
                    for i, j, p in rekomendasi)
    html(f'<div class="card-grid">{kartu}</div>')


def halaman_tahap6(df: pd.DataFrame, h: rc.Hasil) -> None:
    header_tahap(6, "Penyimpanan Model & Simulasi Prediksi",
                 "Mencoba model pada data baru, seperti pada prototipe aplikasi.")
    model, scaler, sumber = model_aktif(h)
    kolom = list(scaler.feature_names_in_)
    daftar_prov = sorted(df["Province"].unique())
    t_baru, t_uji, t_model = st.tabs(["🌱 Prediksi Data Baru", "🧪 Simulasi 3 Data Uji", "💾 Model (.joblib)"])

    with t_baru:
        st.write("Pilih provinsi, ubah kondisi lahan dan cuaca, lalu lihat prediksi kategori produksinya.")
        prov = st.selectbox("Provinsi", daftar_prov,
                            index=daftar_prov.index("Jawa Timur") if "Jawa Timur" in daftar_prov else 0)
        med = df.loc[df["Province"] == prov, rc.FITUR_NUMERIK].median()
        with st.form("form_prediksi"):
            c1, c2 = st.columns(2)
            ha = c1.number_input("Luas panen (ha)", min_value=0.0, value=float(med["Harvested Area"]),
                                 step=1000.0, key=f"ha_{prov}")
            hujan = c2.number_input("Curah hujan (mm)", min_value=0.0, value=float(med["Rainfall"]),
                                    step=10.0, key=f"hujan_{prov}")
            lembap = c1.number_input("Kelembapan (%)", min_value=0.0, max_value=100.0,
                                     value=float(med["Humidity"]), step=1.0, key=f"lembap_{prov}")
            suhu = c2.number_input("Suhu (°C)", min_value=0.0, max_value=50.0,
                                   value=float(med["Temperature"]), step=0.5, key=f"suhu_{prov}")
            th = st.slider("Threshold keputusan", 0.20, 0.80, float(rc.THRESHOLD_FINAL), 0.05)
            st.form_submit_button("🌾 Prediksi produksi")

        if ha > df["Harvested Area"].max() * 1.5:
            st.warning("Luas panen jauh di atas rentang data latih; prediksi mungkin kurang andal.")
        baris = rc.bangun_input(prov, ha, hujan, lembap, suhu, kolom)
        prob = float(rc.prediksi_probabilitas(model, scaler, baris)[0])
        tinggi = prob >= th
        kelas = "tinggi" if tinggi else "rendah"
        teks = "PRODUKSI TINGGI" if tinggi else "PRODUKSI RENDAH"
        ikon = "🌾" if tinggi else "🥀"
        html(f'<div class="hasil {kelas}">{ikon} {teks}'
             f'<small>Probabilitas Produksi Tinggi {prob:.1%} · threshold {th:.0%}</small></div>')
        html(f'<div class="meter"><div class="meter-fill" style="width:{prob * 100:.1f}%"></div>'
             f'<div class="meter-th" style="left:{th * 100:.1f}%"></div></div>'
             '<div class="meter-lbl"><span>0% (Rendah)</span><span>garis cokelat = threshold</span>'
             '<span>100% (Tinggi)</span></div>')
        st.caption(f"Rentang luas panen pada data: {df['Harvested Area'].min():,.0f}–"
                   f"{df['Harvested Area'].max():,.0f} ha.")

    with t_uji:
        st.write("Mengikuti template tugas: model memprediksi 3 sampel pertama data uji.")
        x3 = h.x_test_asli.reindex(columns=kolom, fill_value=0).iloc[:3]
        probs = rc.prediksi_probabilitas(model, scaler, x3)
        baris_hasil = []
        for no, ((idx, baris_x), p) in enumerate(zip(x3.iterrows(), probs), 1):
            baris_hasil.append({
                "Data Uji": f"#{no}",
                "Provinsi": rc.provinsi_dari_dummy(baris_x, daftar_prov),
                "Luas Panen (ha)": int(baris_x["Harvested Area"]),
                "Kelas Asli": "Tinggi" if h.y_test_class.loc[idx] == 1 else "Rendah",
                "Probabilitas Tinggi": f"{p:.2%}",
                "Keputusan": ("POSITIF (PRODUKSI TINGGI)" if p >= rc.THRESHOLD_FINAL
                              else "NEGATIF (PRODUKSI RENDAH)")})
        st.dataframe(pd.DataFrame(baris_hasil), hide_index=True)
        st.caption(f"Threshold yang dipakai: {rc.THRESHOLD_FINAL:.2f}")

    with t_model:
        if sumber == "joblib":
            callout(f"Model dimuat dari file <code>{rc.MODEL_FILE}</code> dan <code>{rc.SCALER_FILE}</code> "
                    "(hasil notebook Colab).", "good")
        else:
            callout(f"File <code>{rc.MODEL_FILE}</code> dan <code>{rc.SCALER_FILE}</code> belum ada di folder "
                    "aplikasi, sehingga aplikasi memakai model yang dilatih ulang dari dataset dengan langkah "
                    "yang sama seperti notebook. Letakkan kedua file dari Colab di folder ini untuk memakai "
                    "model notebook secara langsung.")
        a, b = st.columns(2)
        with a:
            st.download_button("⬇️ Unduh model (.joblib)", rc.objek_ke_bytes(model),
                               file_name=rc.MODEL_FILE, mime="application/octet-stream")
        with b:
            st.download_button("⬇️ Unduh scaler (.joblib)", rc.objek_ke_bytes(scaler),
                               file_name=rc.SCALER_FILE, mime="application/octet-stream")
        st.caption("Gunakan file .joblib dengan versi scikit-learn yang sama saat memuatnya kembali.")
        st.code(
            "import joblib\n"
            f"model = joblib.load('{rc.MODEL_FILE}')\n"
            f"scaler = joblib.load('{rc.SCALER_FILE}')\n"
            "x_baru = pd.DataFrame(scaler.transform(fitur_mentah), columns=fitur_mentah.columns)\n"
            "prob = model.predict_proba(x_baru)[:, 1]\n"
            f"keputusan = 'PRODUKSI TINGGI' if prob[0] >= {rc.THRESHOLD_FINAL} else 'PRODUKSI RENDAH'",
            language="python")


def halaman_kesimpulan(h: rc.Hasil) -> None:
    header_tahap("KESIMPULAN", "Kesimpulan dan Keterbatasan", "Ringkasan hasil proyek dan hal yang perlu diperhatikan.")
    baris = h.tabel_tuning.iloc[0]
    m = rc.metrik_threshold(h.y_test_class, h.prob_uji, rc.THRESHOLD_FINAL)
    st.subheader("Kesimpulan")
    st.markdown(
        f"- Proyek ini membangun klasifikasi biner produksi padi (Tinggi vs Rendah) pada 34 provinsi tahun "
        f"2018–2023 dan membandingkan 4 algoritma dengan GridSearchCV serta threshold tuning.\n"
        f"- Model final: **{h.nama_terbaik}** (AUC cross-validation {d(baris['AUC CV'], 4)}) dengan threshold "
        f"**{d(rc.THRESHOLD_FINAL)}** (prioritas Recall kelas Produksi Tinggi).\n"
        f"- Pada data uji: Recall {d(m['recall'])}, Precision {d(m['precision'])}, Accuracy {d(m['accuracy'])}.\n"
        f"- Faktor paling menentukan adalah **{h.tabel_fitur.iloc[0]['Fitur']}**; variabel cuaca berkontribusi "
        "jauh lebih kecil pada data ini.")
    st.subheader("Keterbatasan")
    st.markdown(
        f"- Data hanya {len(h.df)} baris dan data uji {len(h.x_test)} baris, sehingga metrik pada data uji "
        "mudah berfluktuasi.\n"
        "- Setiap provinsi muncul 6 kali (satu per tahun) dan split bersifat acak, sehingga provinsi yang sama "
        "bisa berada di data latih dan uji. Estimasi performa bisa lebih optimis untuk provinsi baru.\n"
        "- Batas Tinggi/Rendah ditentukan dari median data, bukan standar mutlak.\n"
        "- Data cuaca bersifat agregat per provinsi per tahun.")
    st.subheader("Sumber & referensi")
    st.markdown(f"- Dataset: [{URL_DATASET}]({URL_DATASET})\n- Jurnal referensi: [{URL_JURNAL}]({URL_JURNAL})")


# ==========================================================================
# Aplikasi utama
# ==========================================================================
def main() -> None:
    st.set_page_config(page_title="Prediksi Produksi Padi Indonesia", page_icon="🌾", layout="wide")
    html(CSS)

    st.sidebar.markdown('<div class="sidebar-brand">🌾 Padi Nusantara</div>'
                        '<div class="sidebar-sub">Prediksi produksi padi · Tugas Besar Data Science</div>',
                        unsafe_allow_html=True)
    halaman = st.sidebar.radio("Navigasi", MENU, label_visibility="collapsed")
    st.sidebar.markdown("---")
    st.sidebar.caption("Dataset & jurnal rujukan tersedia di halaman Beranda dan Kesimpulan.")

    df = muat_dataset()
    h = _hitung(df, (df.shape, float(df["Production"].sum())))

    if halaman == MENU[0]:
        halaman_beranda(df, h)
    elif halaman == MENU[1]:
        halaman_tahap1(df)
    elif halaman == MENU[2]:
        halaman_tahap2(df, h)
    elif halaman == MENU[3]:
        halaman_tahap3(h)
    elif halaman == MENU[4]:
        halaman_tahap4(h)
    elif halaman == MENU[5]:
        halaman_tahap5(h)
    elif halaman == MENU[6]:
        halaman_tahap6(df, h)
    else:
        halaman_kesimpulan(h)

    html('<div class="footer-note">🌾 Tugas Besar Data Science · Klasifikasi Produksi Padi Indonesia 2018–2023</div>')


if __name__ == "__main__":
    main()
