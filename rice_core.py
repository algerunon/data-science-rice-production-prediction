"""
rice_core.py
Logika data & model untuk aplikasi Streamlit "Prediksi Produksi Padi Indonesia".

Seluruh langkah di sini mengikuti notebook Google Colab (Tahap 1-6):
  - target klasifikasi dibentuk dari median produksi DATA LATIH
  - kolom Year dibuang, Province di-one-hot (drop_first=True)
  - split 80:20 (random_state=42), lalu StandardScaler di-fit hanya pada data latih
  - 4 algoritma dibandingkan, di-tuning dengan GridSearchCV (cv=5, scoring='roc_auc')
  - model final = AUC cross-validation tertinggi, threshold keputusan 0.35
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (GridSearchCV, cross_val_predict,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
FITUR_NUMERIK = ["Harvested Area", "Rainfall", "Humidity", "Temperature"]
KOLOM_WAJIB = ["Province", "Year", "Harvested Area", "Production",
               "Rainfall", "Humidity", "Temperature"]

DATA_FILE = "Data_Tanaman_Padi_Indonesia_2018-2023_Erlin_New.csv"
MODEL_FILE = "model_rice_production_final.joblib"
SCALER_FILE = "scaler_rice.joblib"

THRESHOLD_FINAL = 0.35
BATAS_IMBALANCED = 0.40
THRESHOLD_OOF = [0.50, 0.45, 0.40, 0.35, 0.30]
THRESHOLD_UJI = [0.50, 0.40, 0.35]


# --------------------------------------------------------------------------
# Tahap 1 - membaca data
# --------------------------------------------------------------------------
def baca_data(sumber) -> pd.DataFrame:
    """Membaca CSV (path atau file-like) dan memastikan kolom wajib tersedia."""
    df = pd.read_csv(sumber)
    hilang = [k for k in KOLOM_WAJIB if k not in df.columns]
    if hilang:
        raise ValueError("Kolom wajib tidak ditemukan di CSV: " + ", ".join(hilang))
    return df


def cari_file_data(folder: str) -> str | None:
    """Mencari file dataset di folder aplikasi."""
    path = os.path.join(folder, DATA_FILE)
    return path if os.path.exists(path) else None


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def model_dasar() -> dict:
    """Empat algoritma dengan parameter default (seperti sel perbandingan di notebook)."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    }


def kandidat_tuning() -> dict:
    """Model + grid parameter untuk GridSearchCV (sama dengan notebook)."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            {"C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], "solver": ["liblinear", "lbfgs"]}),
        "K-Nearest Neighbors": (
            KNeighborsClassifier(),
            {"n_neighbors": [3, 5, 7, 9, 11, 15], "weights": ["uniform", "distance"]}),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE),
            {"n_estimators": [100, 300], "max_depth": [None, 5, 10]}),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {"max_depth": [2, 3, 5, 8], "min_samples_leaf": [1, 2, 5]}),
    }


def metrik_threshold(y_true, prob, threshold: float) -> dict:
    """Metrik kelas Produksi Tinggi pada threshold tertentu."""
    pred = (np.asarray(prob) >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "cm": confusion_matrix(y_true, pred, labels=[0, 1]),
    }


# --------------------------------------------------------------------------
# Hasil lengkap analisis
# --------------------------------------------------------------------------
@dataclass
class Hasil:
    # data & preprocessing (Tahap 2)
    df: pd.DataFrame
    df_encoded: pd.DataFrame
    x_train_asli: pd.DataFrame
    x_test_asli: pd.DataFrame
    x_train: pd.DataFrame            # sudah distandarisasi
    x_test: pd.DataFrame             # sudah distandarisasi
    y_train: pd.Series
    y_test: pd.Series
    y_train_class: pd.Series
    y_test_class: pd.Series
    median_train: float
    scaler: StandardScaler
    # Tahap 3
    tabel_dasar: pd.DataFrame = None
    rasio_minor: float = 0.0
    pakai_smote: bool = False
    # Tahap 4
    tabel_tuning: pd.DataFrame = None
    model_tuned: dict = field(default_factory=dict)
    nama_terbaik: str = ""
    model_final: object = None
    roc: dict = field(default_factory=dict)
    prob_uji: np.ndarray = None
    prob_oof: np.ndarray = None
    tabel_oof: pd.DataFrame = None
    tabel_uji: pd.DataFrame = None
    # Tahap 5
    tabel_fitur: pd.DataFrame = None


def siapkan_data(df: pd.DataFrame) -> dict:
    """Tahap 2: drop Year, one-hot, split, median dari data latih, scaling."""
    d = df.drop(columns=["Year"])
    enc = pd.get_dummies(d, drop_first=True)
    x = enc.drop(columns=["Production"])
    y = enc["Production"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_STATE)

    median_train = float(y_train.median())
    y_train_class = (y_train > median_train).astype(int)
    y_test_class = (y_test > median_train).astype(int)

    scaler = StandardScaler()
    x_train_s = pd.DataFrame(scaler.fit_transform(x_train),
                             columns=x_train.columns, index=x_train.index)
    x_test_s = pd.DataFrame(scaler.transform(x_test),
                            columns=x_test.columns, index=x_test.index)
    return dict(df=df, df_encoded=enc,
                x_train_asli=x_train.copy(), x_test_asli=x_test.copy(),
                x_train=x_train_s, x_test=x_test_s,
                y_train=y_train, y_test=y_test,
                y_train_class=y_train_class, y_test_class=y_test_class,
                median_train=median_train, scaler=scaler)


def importance_model(model, kolom) -> pd.DataFrame:
    """Koefisien (LR) atau feature importance (model pohon) per fitur."""
    if hasattr(model, "coef_"):
        nilai = model.coef_[0]
    elif hasattr(model, "feature_importances_"):
        nilai = model.feature_importances_
    else:
        raise ValueError("Model tidak punya coef_ / feature_importances_")
    tabel = pd.DataFrame({"Fitur": list(kolom), "Pengaruh": nilai})
    tabel["Abs"] = tabel["Pengaruh"].abs()
    return tabel.sort_values("Abs", ascending=False).reset_index(drop=True)


def hitung_semua(df: pd.DataFrame) -> Hasil:
    """Menjalankan seluruh pipeline notebook dan mengembalikan semua hasilnya."""
    h = Hasil(**siapkan_data(df))
    xtr, xte = h.x_train, h.x_test
    ytr, yte = h.y_train_class, h.y_test_class

    # ---- Tahap 3: perbandingan 4 model (default) + cek keseimbangan kelas
    baris = []
    for nama, model in model_dasar().items():
        model.fit(xtr, ytr)
        pred = model.predict(xte)
        prob = model.predict_proba(xte)[:, 1]
        baris.append({"Algoritma": nama,
                      "Accuracy": round(accuracy_score(yte, pred), 4),
                      "ROC-AUC": round(roc_auc_score(yte, prob), 4)})
    h.tabel_dasar = (pd.DataFrame(baris)
                     .sort_values("ROC-AUC", ascending=False).reset_index(drop=True))
    h.rasio_minor = float(ytr.value_counts(normalize=True).min())
    h.pakai_smote = h.rasio_minor < BATAS_IMBALANCED

    # ---- Tahap 4: GridSearchCV untuk 4 algoritma
    hasil_tuning = []
    for nama, (model, grid) in kandidat_tuning().items():
        gs = GridSearchCV(model, grid, cv=5, scoring="roc_auc", n_jobs=-1)
        gs.fit(xtr, ytr)
        pred = gs.predict(xte)
        prob = gs.predict_proba(xte)[:, 1]
        h.model_tuned[nama] = gs.best_estimator_
        fpr, tpr, _ = roc_curve(yte, prob)
        h.roc[nama] = (fpr, tpr, roc_auc_score(yte, prob))
        hasil_tuning.append({
            "Algoritma": nama,
            "Best Params": str(gs.best_params_),
            "AUC CV": round(gs.best_score_, 4),
            "Accuracy Test": round(accuracy_score(yte, pred), 4),
            "AUC Test": round(roc_auc_score(yte, prob), 4)})
    h.tabel_tuning = (pd.DataFrame(hasil_tuning)
                      .sort_values("AUC CV", ascending=False).reset_index(drop=True))
    h.nama_terbaik = h.tabel_tuning.loc[0, "Algoritma"]
    h.model_final = h.model_tuned[h.nama_terbaik]

    # ---- Threshold tuning
    h.prob_uji = h.model_final.predict_proba(xte)[:, 1]
    h.prob_oof = cross_val_predict(clone(h.model_final), xtr, ytr, cv=5,
                                   method="predict_proba")[:, 1]
    h.tabel_oof = pd.DataFrame([
        {"Threshold": th,
         "Recall": round(m["recall"], 4), "Precision": round(m["precision"], 4)}
        for th in THRESHOLD_OOF for m in [metrik_threshold(ytr, h.prob_oof, th)]])
    h.tabel_uji = pd.DataFrame([
        {"Threshold": th,
         "Recall": round(m["recall"], 4), "Precision": round(m["precision"], 4),
         "F1": round(m["f1"], 4)}
        for th in THRESHOLD_UJI for m in [metrik_threshold(yte, h.prob_uji, th)]])

    # ---- Tahap 5: pengaruh fitur
    h.tabel_fitur = importance_model(h.model_final, xtr.columns)
    return h


# --------------------------------------------------------------------------
# Tahap 6 - inferensi
# --------------------------------------------------------------------------
def bangun_input(provinsi: str, harvested_area: float, rainfall: float,
                 humidity: float, temperature: float, kolom) -> pd.DataFrame:
    """Membuat 1 baris fitur mentah dengan urutan kolom yang sama seperti x_train."""
    baris = pd.DataFrame(0.0, index=[0], columns=list(kolom))
    baris.loc[0, "Harvested Area"] = float(harvested_area)
    baris.loc[0, "Rainfall"] = float(rainfall)
    baris.loc[0, "Humidity"] = float(humidity)
    baris.loc[0, "Temperature"] = float(temperature)
    nama_kolom = f"Province_{provinsi}"
    if nama_kolom in baris.columns:      # provinsi acuan (Aceh) tidak punya kolom
        baris.loc[0, nama_kolom] = 1.0
    return baris


def prediksi_probabilitas(model, scaler, fitur_mentah: pd.DataFrame) -> np.ndarray:
    """Standarisasi dengan scaler lalu hitung probabilitas kelas Produksi Tinggi."""
    x = pd.DataFrame(scaler.transform(fitur_mentah), columns=fitur_mentah.columns,
                     index=fitur_mentah.index)
    return model.predict_proba(x)[:, 1]


def provinsi_dari_dummy(baris: pd.Series, daftar_provinsi: list[str]) -> str:
    """Membaca nama provinsi dari kolom one-hot (provinsi acuan = abjad pertama)."""
    for kolom, nilai in baris.items():
        if kolom.startswith("Province_") and float(nilai) == 1.0:
            return kolom[len("Province_"):]
    return sorted(daftar_provinsi)[0]


def muat_model_tersimpan(folder: str):
    """Memuat model + scaler .joblib hasil notebook jika tersedia dan kompatibel."""
    p_model = os.path.join(folder, MODEL_FILE)
    p_scaler = os.path.join(folder, SCALER_FILE)
    if not (os.path.exists(p_model) and os.path.exists(p_scaler)):
        return None
    try:
        model = joblib.load(p_model)
        scaler = joblib.load(p_scaler)
        kolom = list(scaler.feature_names_in_)
        if getattr(model, "n_features_in_", len(kolom)) != len(kolom):
            return None
        return model, scaler
    except Exception:
        return None


def objek_ke_bytes(obj) -> bytes:
    """Serialisasi objek ke bytes (untuk tombol unduh .joblib)."""
    buf = io.BytesIO()
    joblib.dump(obj, buf)
    return buf.getvalue()
