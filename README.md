# 🍓 SweetStat
**Sweet insights from your data**

**SweetStat** (*Smart Workflow for Exploratory & Evaluation Tools in Statistical & Analytical Tasks*) adalah aplikasi web berbasis *machine learning* yang digunakan untuk melakukan analisis *supervised learning* maupun *unsupervised learning* tanpa perlu menuliskan kode program secara langsung.

**Live Demo:** [https://sweetstat-machine-learning-project.streamlit.app/](https://sweetstat-machine-learning-project.streamlit.app/)

---

## Alur Penggunaan Aplikasi SweetStat

1. **Upload Data**  
   Pengguna membuka menu **Upload Data**, lalu mengunggah dataset berformat **CSV** (maksimal **5 MB**, **5.000 baris**, dan **30 variabel**) serta memilih *delimiter* yang sesuai. Setelah berhasil diunggah, pengguna dapat melihat *preview* dataset beserta ringkasan informasi awal seperti jumlah observasi, jumlah variabel, *missing values*, dan statistik ringkas data.

2. **Supervised Learning**  
   Pengguna membuka tab/menu **Supervised Learning**, kemudian menentukan variabel target ($Y$), jenis permasalahan (*klasifikasi* atau *regresi*), variabel fitur ($X$), algoritma, parameter model, serta proporsi data *training* dan *testing*. Setelah itu, pengguna mengklik tombol **"Mulai Analisis"** untuk melatih model dan melihat hasil prediksi, metrik evaluasi, serta visualisasi yang dihasilkan.

3. **Unsupervised Learning**  
   Pengguna membuka tab/menu **Unsupervised Learning**, lalu memilih minimal dua fitur numerik, menentukan algoritma *clustering* (seperti *K-Means* atau *Gaussian Mixture Model*), serta mengatur parameter yang dibutuhkan (termasuk standardisasi fitur bila diperlukan). Setelah itu, pengguna mengklik tombol **"Mulai Analisis"** untuk menjalankan pengelompokan data dan melihat hasil *cluster*, keanggotaan *cluster*, visualisasi, serta metrik evaluasi *clustering*.

4. **Results**  
   Pengguna membuka menu **Results** untuk melihat rangkuman hasil analisis *supervised learning* dan *unsupervised learning* dalam bentuk tabel maupun visualisasi. Pengguna juga dapat mengunduh tabel hasil dalam format **CSV** serta mengunduh paket lengkap hasil (tabel, visualisasi, dan ringkasan evaluasi) dalam format **ZIP**.

---

## Nama Anggota dan Pembagian Tugas

| Nama Anggota | NIM | Pembagian Tugas |
| :--- | :--- | :--- |
| Agia Syafa Bestari | 24031030023 | Modul Random Forest, Modul KNN, Deployment web |
| Amalia Dzikrunnisa Mahpud | 24031030035 | Arsitektur web, Landing page dan homescreen, Modul Logistic Regression, Deployment web |
| Nur'aini Ramadhani | 24031030041 | Tab Upload Dataset, Modul Decision Tree, Deployment web |
| Nuriva Mulia Ariyanto | 24031030044 | Modul GMM, Tab Results, Deployment web |
| Eka Dila Pratiwi | 24031030049 | Tab Upload Dataset, Modul K-Means, Deployment web |
