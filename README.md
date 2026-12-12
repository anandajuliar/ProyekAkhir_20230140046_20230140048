# Analisis Spasial-Temporal dan Prediksi Kategori Kejahatan Kota Chicago (2012–2017)

Proyek Akhir Mata Kuliah Analisis Big Data yang mengimplementasikan alur pengolahan data terdistribusi _end-to-end_ menggunakan **Apache Hadoop (HDFS)**, **Apache Hive**, **Apache Spark (PySpark MLlib)**, dan **Tableau Public** untuk menganalisis pola kriminalitas Kota Chicago serta memprediksi empat kategori makro kejahatan menggunakan algoritma **Random Forest Classifier**.

**Anggota Kelompok:**

- **Ananda Julia R** — `20230140046`
- **Nachma Olivia** — `20230140048`

---

## 1. Deskripsi Proyek

Permasalahan utama dalam analisis kriminalitas perkotaan skala besar adalah tingginya volume dan kompleksitas dimensi ruang-waktu (_spatio-temporal_) yang tidak efisien jika diolah menggunakan komputasi konvensional. Proyek ini membangun _pipeline_ Big Data terintegrasi untuk:

1. Menyimpan dan mengelola dataset catatan kriminalitas Kota Chicago secara terdistribusi menggunakan **HDFS** dan **Apache Hive**.
2. Melakukan pembersihan data (_spatial bounding box filtering_), normalisasi lokasi kejadian, ekstraksi fitur temporal, dan pengelompokan 15 jenis kejahatan utama menjadi **4 kategori makro** secara paralel menggunakan **PySpark**.
3. Melatih dan mengevaluasi model klasifikasi multikelas **Random Forest** berbasis pembagian data kronologis (_time-based splitting_) pada **PySpark MLlib** untuk memprediksi kategori kejahatan tanpa kebocoran data (_data leakage_).
4. Menyajikan temuan analisis deskriptif dan evaluasi model ke dalam dashboard interaktif berbasis web (**Tableau Public** dan halaman statis **HTML/CSS**).

---

## 2. Sumber Data & Karakteristik Dataset

- **Nama Dataset:** Crimes in Chicago (`Chicago_Crimes_2012_to_2017.csv`)
- **Penyedia & Sumber Resmi:** Kaggle — Chicago Police Department (CPD) Open Data Portal
  - **Tautan Resmi:** [https://www.kaggle.com/datasets/currie32/crimes-in-chicago](https://www.kaggle.com/datasets/currie32/crimes-in-chicago)
  - **Lisensi / Izin Penggunaan:** Public Domain / City of Chicago Open Data Terms of Use
- **Karakteristik Dataset:**
  - **Volume Data Mentah:** `1.048.575` baris $\times$ `22` kolom (`224,7 MB`, format `.csv`).
  - **Volume Data Bersih (Hasil Preprocessing):** `1.020.073` baris $\times$ `15` kolom (periode kejadian 2012–2016 setelah penyaringan koordinat valid Kota Chicago dan seleksi 15 jenis kejahatan utama).
  - **Variabel Utama:** `ID`, `Date`, `Primary Type`, `Location Description`, `Arrest`, `Domestic`, `Beat`, `District`, `Community Area`, `Year`, `Latitude`, dan `Longitude`.
- **Cara Mendapatkan Dataset:**
  1. Unduh berkas penuh `Chicago_Crimes_2012_to_2017.csv` melalui tautan Kaggle di atas.
  2. _(Untuk pengujian cepat / replikasi ringan)_, tersedia berkas sampel 100 baris di dalam repositori ini pada direktori `data/sample_chicago_crimes.csv`.

---

## 3. Struktur Folder Repositori

Struktur direktori disusun secara modular untuk memisahkan kode pemrosesan, sampel dataset, halaman visualisasi web, dan dokumentasi:

```text
ProyekAkhir_20230140046_20230140048/
├── code/
│   ├── 01_hive_setup.sql              # Skrip DDL pembuatan database & external table di Apache Hive
│   └── chicago_pipeline_hive.py       # Skrip utama PySpark (Preprocessing, Feature Engineering, Training RF, & Export CSV)
├── data/
│   └── sample_chicago_crimes.csv      # Sampel dataset (100 baris) untuk pengujian skema & replikasi cepat
├── index.html                         # Halaman web statis (HTML/CSS) yang menyematkan 6 visualisasi Tableau Public
├── requirements.txt                   # Daftar dependensi library Python
└── README.md                          # Dokumentasi proyek, dependensi, dan panduan menjalankan kode
```

---

## 4. Kebutuhan Sistem & Dependensi

### A. Infrastruktur Big Data

- **Sistem Operasi:** Ubuntu Linux `22.04 LTS` (atau Windows Subsystem for Linux / WSL2 Ubuntu)
- **Java Runtime Environment:** OpenJDK 8 (`1.8.0_504`)
- **Distributed Storage & Resource Manager:** Apache Hadoop `3.3.x` (HDFS & YARN)
- **Data Warehouse:** Apache Hive `4.0.1` (`HiveServer2` & `Beeline`)
- **Distributed Processing & Machine Learning:** Apache Spark `3.5.9` (`PySpark SQL` & `PySpark MLlib`)

### B. Dependensi Python (`Python 3.10+`)

Instal library yang tercantum pada `requirements.txt` untuk menjalankan pipeline pemrosesan dan pemodelan:

```bash
pip install -r requirements.txt
```

Isi `requirements.txt`:

- `pyspark==3.5.9`
- `pandas>=2.0.0`
- `numpy>=1.24.0`

---

## 5. Langkah Menjalankan Proyek (Step-by-Step)

### Tahap 1: Clone Repositori & Persiapan Direktori Output

```bash
git clone [https://github.com/anandajuliar/ProyekAkhir_20230140046_20230140048.git](https://github.com/anandajuliar/ProyekAkhir_20230140046_20230140048.git)
cd ProyekAkhir_20230140046_20230140048
mkdir -p output
```

### Tahap 2: Aktivasi Hadoop (HDFS & YARN) dan Data Ingestion

1. Jalankan layanan HDFS dan YARN, lalu verifikasi seluruh daemon aktif (`NameNode`, `DataNode`, `ResourceManager`, `NodeManager`):
   ```bash
   start-dfs.sh
   start-yarn.sh
   jps
   ```
2. Buat direktori pada HDFS dan unggah dataset mentah (gunakan dataset penuh dari Kaggle atau berkas sampel `data/sample_chicago_crimes.csv` untuk uji coba cepat):
   ```bash
   hdfs dfs -mkdir -p /user/chicago_crime/raw
   hdfs dfs -put /path/ke/Chicago_Crimes_2012_to_2017.csv /user/chicago_crime/raw/
   hdfs dfs -ls -h /user/chicago_crime/raw
   ```

### Tahap 3: Pembuatan Data Warehouse di Apache Hive

Aktifkan `HiveServer2` dan jalankan skrip `code/01_hive_setup.sql` menggunakan `Beeline` untuk memetakan skema tabel eksternal `raw_crimes` di database `chicago_crime_db`:

```bash
nohup hiveserver2 > hiveserver2.log 2>&1 &
beeline -u "jdbc:hive2://localhost:10000/default;auth=noSasl" -f code/01_hive_setup.sql
```

### Tahap 4: Preprocessing, Pemodelan Random Forest, & Ekspor CSV (PySpark)

Jalankan skrip utama `code/chicago_pipeline_hive.py` menggunakan `spark-submit`:

```bash
spark-submit --master "local[2]" --driver-memory 4g code/chicago_pipeline_hive.py
```

**Tahapan Eksekusi di Dalam Skrip:**

1. **Preprocessing & Feature Engineering:** Menyaring koordinat wilayah Kota Chicago (`Latitude` 41.6–42.1, `Longitude` -88.0 s.d. -87.5), membersihkan nilai kosong, mengekstrak fitur waktu (`Hour`, `DayOfWeek`, `Month`, `Is_Weekend`, `Time_Shift`), dan memetakan 15 jenis kejahatan menjadi 4 kelas target (`Macro_Category`).
2. **Time-Based Splitting:** Membagi dataset secara kronologis menjadi **996.147 baris data latih (2012–2015)** dan **23.926 baris data uji (2016)**.
3. **Training & Hyperparameter Tuning:** Mengevaluasi 4 konfigurasi _Random Forest Classifier_ dan memilih model terbaik **Exp 4** (`numTrees=100`, `maxDepth=14`, `maxBins=32`, `minInstancesPerNode=5`).
4. **Export Output:** Menyimpan hasil prediksi ke berkas `output/Chicagofinal7_wsl.csv` sebagai sumber data visualisasi Tableau.

### Tahap 5: Membuka Dashboard Visualisasi Interaktif

Visualisasi dibangun menggunakan **Tableau Public** dan dibungkus dalam berkas web statis murni (`index.html`) berbasis HTML/CSS tanpa memerlukan server Python maupun instalasi _backend_ tambahan:

- **Membuka Halaman Web (`index.html`) Secara Langsung:**
  1. Pastikan perangkat terhubung ke internet (untuk memuat _embed_ visualisasi dari server Tableau Public).
  2. Klik dua kali berkas **`index.html`** di direktori utama repositori (atau klik kanan $\rightarrow$ **Open with** $\rightarrow$ pilih browser seperti Google Chrome / Microsoft Edge) untuk melihat seluruh panel visualisasi (Confusion Matrix, Distribusi Kategori, Peta Sebaran Spasial Chicago, Tren Musiman Bulanan, Distribusi Shift Waktu, dan Top Lokasi TKP).
- **Tautan Langsung Tableau Public:** [Chicago Crime Analytics Dashboard](https://public.tableau.com/views/Chicago-Crime-Analytics-Dashboard/Dashboard1)

---

## 6. Ringkasan Hasil Evaluasi Model (Data Uji Tahun 2016)

| Skenario Eksperimen  | Konfigurasi Hyperparameter                                  |  Accuracy  | Weighted Precision | Weighted Recall |  F1-Score  |
| :------------------- | :---------------------------------------------------------- | :--------: | :----------------: | :-------------: | :--------: |
| Exp 1 (Baseline)     | `numTrees=50, maxDepth=12, minInstances=1`                  |   53,25%   |       55,16%       |     53,25%      |   48,72%   |
| Exp 2 (Deeper Trees) | `numTrees=50, maxDepth=13, minInstances=2`                  |   53,64%   |       55,46%       |     53,64%      |   49,32%   |
| Exp 3 (More Trees)   | `numTrees=100, maxDepth=13, minInstances=5`                 |   53,49%   |       55,25%       |     53,49%      |   49,01%   |
| **Exp 4 (Terbaik)**  | **`numTrees=100, maxDepth=14, maxBins=32, minInstances=5`** | **53,97%** |     **55,94%**     |   **53,97%**    | **49,74%** |
