# Prediksi Produksi Padi Indonesia — Aplikasi Streamlit

Visualisasi Tugas Besar Data Science (klasifikasi Produksi Tinggi vs Rendah, 34 provinsi, 2018–2023).
Setiap halaman mengikuti 6 tahap pada notebook Google Colab.

## Isi folder
| Berkas | Fungsi |
|---|---|
| `app.py` | Tampilan Streamlit (8 halaman: Beranda, Tahap 1–6, Kesimpulan) |
| `rice_core.py` | Logika data dan model (sama dengan notebook) |
| `Data_Tanaman_Padi_Indonesia_2018-2023_Erlin_New.csv` | Dataset |
| `.streamlit/config.toml` | Tema warna pertanian |
| `requirements.txt` | Daftar library |

## Menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```
Saat pertama dibuka, aplikasi melatih model dari dataset (sekitar 10 detik, lalu disimpan di cache).

## Memakai model dari Colab (opsional)
Setelah menjalankan notebook, unduh `model_rice_production_final.joblib` dan `scaler_rice.joblib` dari Colab,
lalu letakkan di folder yang sama dengan `app.py`. Pada Tahap 6 aplikasi akan memuat kedua file itu.
Jika file tidak ada atau versi scikit-learn berbeda sehingga gagal dimuat, aplikasi otomatis memakai
model yang dilatih ulang dari dataset dengan langkah yang sama seperti notebook.

## Deploy ke Streamlit Community Cloud
Unggah seluruh isi folder ini ke repositori GitHub, lalu pilih `app.py` sebagai file utama.

## Sumber
- Dataset: https://doi.org/10.21227/xqkt-z292
- Jurnal referensi: https://doi.org/10.1109/ACCESS.2024.3478738
