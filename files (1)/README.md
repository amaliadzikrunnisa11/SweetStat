# Berrylytics: Machine Learning Dashboard

Aplikasi web Streamlit untuk Supervised dan Unsupervised Learning tanpa coding.
Proyek UAS Pembelajaran Mesin Statistika 2026.

**Demo online:** (isi URL Streamlit Community Cloud)

## Fitur
- **Upload Data**: CSV (maks. 5 MB, 5.000 baris, 30 variabel), preview, statistik deskriptif, missing value, rekomendasi analisis.
- **Supervised Learning**: Logistic Regression, Decision Tree, Random Forest, KNN (klasifikasi dan regresi), parameter dasar, proporsi training/testing, metrik + visualisasi.
- **Unsupervised Learning**: K-Means, Gaussian Mixture (GMM), metrik Silhouette / Davies-Bouldin / Calinski-Harabasz, visualisasi PCA.
- **Results**: ringkasan hasil, unduh CSV dan ZIP (PNG + TXT + CSV).

## Menjalankan lokal
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Push seluruh isi folder ini ke repository GitHub (termasuk folder `assets/`).
2. Buka share.streamlit.io, New app, pilih repo, branch, file utama `app.py`, Deploy.

## Struktur
- `app.py`: aplikasi utama
- `assets/`: gambar desain (opsional, jika kosong aplikasi memakai tampilan cadangan)
- `sample_dataset.csv`: dataset contoh klasifikasi/clustering (Wine)
- `sample_regression.csv`: dataset contoh regresi (Diabetes)
- `requirements.txt`: dependensi

## Anggota dan pembagian tugas
| Nama | NIM | Tugas |
|---|---|---|
| (isi) | (isi) | (isi) |
