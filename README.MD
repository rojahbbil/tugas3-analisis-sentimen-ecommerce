# Analisis Sentimen Ulasan E-Commerce Berbahasa Indonesia

**Tugas 3 — Natural Language Processing (SIF301)**

| Identitas | Keterangan |
| --- | --- |
| **Nama** | Roja Hubbil Khairi |
| **NIM** | 24146036 |
| **Kelas** | 02 |
| **Program Studi** | Sistem Informasi — Fakultas Teknik, Universitas Abulyatama |
| **Dosen Pengampu** | Teuku Rizky Noviandy, S.Kom., M.Kom. |

---

Proyek **Tugas 3 — Analisis Sentimen** yang mengklasifikasikan ulasan e-commerce berbahasa Indonesia ke dalam dua kelas sentimen: **positif** dan **negatif**. Proyek ini membandingkan tiga algoritma klasifikasi, yaitu **Naive Bayes** (`MultinomialNB`), **Logistic Regression**, dan **Support Vector Machine** (`LinearSVC`), dengan ekstraksi fitur **TF-IDF**.

Seluruh proses mulai dari pemuatan dataset, prapemrosesan teks, pembagian data, ekstraksi fitur, pelatihan model, evaluasi, visualisasi confusion matrix, hingga penentuan model terbaik tersedia di dalam notebook [`sentimen.ipynb`](sentimen.ipynb).

---

## Kebutuhan Tugas

| No | Ketentuan | Status | Lokasi di Notebook |
|---:|---|---|---|
| 1 | Dataset ulasan e-commerce berbahasa Indonesia + preprocessing sama dengan Tugas 2 | Selesai | Bagian 2 & 4 |
| 2 | Split data training 80% dan testing 20% | Selesai | Bagian 5 |
| 3 | Ekstraksi fitur teks menggunakan TF-IDF | Selesai | Bagian 6 |
| 4 | Tiga model: Naive Bayes, Logistic Regression, SVM | Selesai | Bagian 7 |
| 5 | Evaluasi Accuracy, Precision, Recall, F1-Score | Selesai | Bagian 7–8 |
| 6 | Confusion Matrix untuk masing-masing model | Selesai | Bagian 9 |
| 7 | Perbandingan performa dan penentuan model terbaik | Selesai | Bagian 8, 10, 11 |

---

## Dataset

File: `dataset_sentimen_kompleks.csv`

| Aspek | Keterangan |
|---|---|
| Jumlah data | 98 ulasan |
| Kolom | `text` (isi ulasan), `sentiment` (label) |
| Distribusi kelas | 49 `negatif`, 49 `positif` (seimbang) |
| Missing value | 0 |
| Duplikat | 0 baris, 0 teks duplikat |
| Panjang ulasan | 6–14 kata (rata-rata 8,74 kata); 38–112 karakter |

Contoh data:

| text | sentiment |
|---|---|
| Sejujurnya, desainnya menarik, sayangnya hampir semua fitur bermasalah. | negatif |
| Tidak sempurna, namun jauh lebih baik daripada sebelumnya. | positif |
| Kualitas produk tidak sesuai dengan harga yang dibayarkan. | negatif |
| Pelayanannya sangat memuaskan dan stafnya ramah. | positif |

Dataset sengaja memuat kalimat dengan konteks kompleks seperti kontras (`tetapi`, `namun`), negasi, dan perbandingan.

---

## Struktur Proyek

```text
D:\nlp\
├── dataset_sentimen_kompleks.csv   # Dataset ulasan e-commerce (input)
├── sentimen.ipynb                  # Notebook utama analisis sentimen (sudah dieksekusi)
└── README.MD                       # Dokumentasi proyek ini
```

---

## Kebutuhan Library

Library utama yang digunakan:

- `pandas`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `jupyter` / `ipykernel` (untuk menjalankan notebook)

Instalasi:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

> Diuji dengan Python 3.13.3, pandas 3.0.4, numpy 2.5.0, scikit-learn 1.9.0, matplotlib 3.11.1, dan seaborn 0.13.2.

---

## Cara Menjalankan

1. Pastikan dataset `dataset_sentimen_kompleks.csv` berada di folder yang sama dengan `sentimen.ipynb`.
2. Buka dan jalankan notebook:

```bash
jupyter notebook sentimen.ipynb
```

lalu pilih **Kernel → Restart & Run All**.

Alternatif melalui terminal (menjalankan ulang seluruh sel dan menyimpan output):

```bash
jupyter nbconvert --to notebook --execute --inplace sentimen.ipynb
```

> Notebook yang tersedia di repositori ini sudah berisi output eksekusi lengkap (tabel dan grafik).

---

## Alur Notebook

| Bagian | Isi |
|---:|---|
| 1 | Import library & konfigurasi (`RANDOM_STATE = 42`) |
| 2 | Memuat dataset & pemeriksaan kualitas data |
| 3 | Eksplorasi data (distribusi sentimen dan jumlah kata) |
| 4 | Prapemrosesan teks (case folding, cleaning, tokenization, stopword removal) |
| 5 | Pembagian data training 80% dan testing 20% (stratified) |
| 6 | Ekstraksi fitur TF-IDF (`max_features=1000`, `ngram_range=(1, 2)`) |
| 7 | Pelatihan dan evaluasi tiga model |
| 8 | Perbandingan performa model (tabel & bar chart) |
| 9 | Confusion matrix setiap model |
| 10 | 5-fold cross-validation sebagai tie-breaker |
| 11 | Penentuan model terbaik dan kesimpulan |
| 12 | Demonstrasi prediksi kalimat baru (opsional) |

### Prapemrosesan Teks

Prapemrosesan sama dengan Tugas 2:

1. **Case folding** — teks diubah menjadi huruf kecil.
2. **Cleaning** — karakter selain huruf dan spasi dihapus (`re.sub(r"[^a-zA-Z\s]", "", text)`).
3. **Tokenization** — teks dipecah menjadi token kata.
4. **Stopword removal** — menghapus stopword: `dan`, `yang`, `di`, `ke`, `dari`, `saya`, `ini`, `itu`, `dengan`, `sehingga`, `akan`, `sangat`.
5. **Menggabungkan token** menjadi kolom `clean_text`.

### Pembagian Data & TF-IDF

- Data training: **78** (39 negatif, 39 positif)
- Data testing: **20** (10 negatif, 10 positif)
- Matriks TF-IDF training: **78 × 614**
- Matriks TF-IDF testing: **20 × 614**

---

## Hasil Evaluasi

### 1. Metrik pada Data Testing (20%)

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Naive Bayes | 0.8500 | 0.8182 | 0.9000 | 0.8571 |
| Logistic Regression | 0.8500 | 0.8182 | 0.9000 | 0.8571 |
| Support Vector Machine | 0.8500 | 0.8182 | 0.9000 | 0.8571 |

Precision, Recall, dan F1-Score dihitung dengan `pos_label="positif"`. Ketiga model menghasilkan skor yang identik pada data testing (17 dari 20 prediksi benar).

### 2. Confusion Matrix

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Naive Bayes | 8 | 2 | 1 | 9 |
| Logistic Regression | 8 | 2 | 1 | 9 |
| Support Vector Machine | 8 | 2 | 1 | 9 |

Keterangan: TN/FP/FN/TP berturut-turut adalah aktual negatif diprediksi negatif, aktual negatif diprediksi positif, aktual positif diprediksi negatif, dan aktual positif diprediksi positif.

### 3. 5-Fold Stratified Cross-Validation (Tie-Breaker)

Karena skor ketiga model identik pada data testing, dilakukan 5-fold stratified cross-validation pada seluruh 98 data menggunakan `Pipeline` (TF-IDF + model) agar tidak terjadi kebocoran data.

| Model | Accuracy (Mean ± Std) | Precision (Mean ± Std) | Recall (Mean ± Std) | F1-Score (Mean ± Std) |
|---|---|---|---|---|
| **Naive Bayes** | 0.8058 ± 0.0389 | 0.8323 ± 0.1035 | 0.7978 ± 0.1076 | **0.8022 ± 0.0423** |
| Support Vector Machine | 0.8058 ± 0.0226 | 0.8341 ± 0.0979 | 0.7978 ± 0.1248 | 0.8006 ± 0.0363 |
| Logistic Regression | 0.8058 ± 0.0226 | 0.8582 ± 0.0915 | 0.7578 ± 0.0990 | 0.7940 ± 0.0303 |

---

## Model Terbaik

**Naive Bayes (`MultinomialNB`)** dipilih sebagai model terbaik:

- Pada data testing, performanya setara dengan Logistic Regression dan SVM (Accuracy 0.8500; F1-Score 0.8571).
- Pada 5-fold cross-validation, Naive Bayes memperoleh rata-rata **F1-Score tertinggi (0.8022)** dibandingkan SVM (0.8006) dan Logistic Regression (0.7940).
- Model paling sederhana dan cepat untuk dilatih.

Perbedaan performa ketiga model sangat tipis dan rentang standar deviasinya saling tumpang tindih, sehingga ketiganya dapat dikatakan berperforma setara secara statistik.

---

## Kesimpulan

1. Dataset ulasan e-commerce berbahasa Indonesia terdiri dari 98 ulasan seimbang (49 negatif, 49 positif) dan telah melalui preprocessing yang sama dengan Tugas 2.
2. Pembagian data 80:20 menghasilkan 78 data training dan 20 data testing secara stratified.
3. TF-IDF dengan unigram dan bigram menghasilkan 614 fitur.
4. Ketiga model memperoleh hasil identik pada data testing: Accuracy 0.8500, Precision 0.8182, Recall 0.9000, F1-Score 0.8571, dengan confusion matrix TN=8, FP=2, FN=1, TP=9.
5. Berdasarkan 5-fold cross-validation, **Naive Bayes** adalah model terbaik dengan rata-rata F1-Score 0.8022.

## Keterbatasan dan Saran

- Dataset hanya berisi 98 ulasan sehingga hasil evaluasi dapat berubah pada data baru atau pembagian data yang berbeda.
- Preprocessing mengikuti Tugas 2 dan belum melakukan stemming maupun penanganan negasi khusus, padahal banyak kalimat mengandung negasi dan kontras.
- Demonstrasi prediksi kalimat baru di bagian akhir notebook bersifat opsional; kalimat *"Aplikasi ini sangat bagus dan mudah digunakan"* masih diprediksi negatif oleh ketiga model karena keterbatasan data latih.
- Saran pengembangan: menambah jumlah data, mencoba variasi n-gram/feature selection, serta menambahkan penanganan negasi dan stemming di luar ketentuan Tugas 2.
