# Earthquake Clustering Analytics — Streamlit

Dashboard ini disesuaikan dengan notebook terbaru `BDDM_4274(1).ipynb`.

## Metodologi yang direplikasi

- Seluruh rentang waktu pada dataset digunakan (notebook tidak memfilter tahun).
- Data mentah memiliki 109.864 baris; setelah seleksi fitur dan missing-value cleaning, notebook melaporkan 109.341 baris.
- Fitur clustering: `magnitude`, `depth`, `phasecount`, `azimuth_gap`.
- Scaling: `MinMaxScaler`.
- Tidak menggunakan PCA sebagai input model final.
- Connectivity: `kneighbors_graph(n_neighbors=10, mode='connectivity', include_self=False)`.
- Model final yang berhasil pada notebook: `AgglomerativeClustering(n_clusters=2, metric='euclidean', linkage='ward')`.
- Distribusi label notebook: Cluster 0 = 49.822 dan Cluster 1 = 59.519.
- Evaluasi notebook yang tercatat: DBI = 0.3143436368894029; Silhouette = 0.7860139030828063.

Elbow Method notebook menggunakan K-Means sebagai eksplorasi jumlah cluster; dendrogram dibuat dari sampel 3.000 observasi. Keduanya bukan model final yang digunakan untuk menghasilkan `Y_pred` di notebook terbaru.

## Struktur project

```text
earthquake_dashboard_v2/
├── app.py
├── build_dataset.py
├── requirements.txt
├── README.md
├── .streamlit/config.toml
└── data/
    └── katalog_gempa_v2.tsv  # letakkan dataset sumber di sini
```

## 1. Siapkan dataset

Salin file `katalog_gempa_v2.tsv` ke folder `data/`.

## 2. Buat virtual environment dan instal dependency

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Jika lingkungan lokal menggunakan Python 3.13, gunakan `py -3.13 -m venv .venv` selama seluruh dependency tersedia untuk versi tersebut.

## 3. Bangun dataset dashboard

```powershell
python build_dataset.py --input "data/katalog_gempa_v2.tsv" --output "data/earthquake_clustered.parquet"
```

Script mempertahankan nilai fitur asli, tanggal, ID kejadian, lokasi, latitude, longitude, dan label cluster. Proses clustering berjalan satu kali secara offline.

Secara default, Silhouette Score dihitung dengan sampel maksimal 5.000 baris agar lebih praktis. Davies-Bouldin Index dihitung pada seluruh data. Untuk menghitung Silhouette seluruh data (lebih berat), jalankan dengan `--silhouette-sample-size 0`.

Contoh jika ingin menguji parameter lain:

```powershell
python build_dataset.py --input "data/katalog_gempa_v2.tsv" --n-clusters 2 --n-neighbors 10
```

Default `n_clusters=2` dan `n_neighbors=10` mengikuti model final yang berhasil dijalankan di notebook terbaru. Jangan mengubahnya tanpa menyimpan dan mengevaluasi konfigurasi baru.

## 4. Jalankan dashboard lokal

```powershell
streamlit run app.py
```

Buka alamat lokal yang ditampilkan Streamlit, biasanya `http://localhost:8501`.

## Fitur dashboard

- KPI jumlah kejadian, rata-rata dan maksimum magnitude, median depth, dan jumlah per cluster.
- Filter tanggal, cluster, magnitude, dan lokasi.
- Tren jumlah gempa bulanan per cluster.
- Distribusi magnitude, depth, dan phase count.
- Profil cluster dari fitur asli (mean, median, standar deviasi, boxplot).
- Peta komposisi cluster berdasarkan grid geografis; warna menunjukkan persentase Cluster 0 dan ukuran menunjukkan jumlah kejadian.
- Peta titik kejadian berbasis sampel, tidak memplot semua titik agar tidak bertumpuk.
- Tabel data dan unduhan CSV sesuai filter.

Latitude dan longitude tidak digunakan sebagai fitur clustering, sama seperti notebook. Peta hanya merupakan analisis geografis pendukung.

## 5. Deploy

Upload `app.py`, `requirements.txt`, `.streamlit/config.toml`, serta hasil olahan `data/earthquake_clustered.parquet` dan `data/model_metrics.json` ke repository GitHub. Dataset TSV sumber tidak perlu diunggah jika tidak ingin membagikan data mentah.

Pastikan Parquet dapat diakses oleh aplikasi saat deploy. Jika ukurannya terlalu besar untuk GitHub, simpan di object storage yang bisa diakses aplikasi dan sesuaikan `DATA_PATH` di `app.py`.
