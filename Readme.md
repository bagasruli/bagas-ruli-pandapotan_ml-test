**# Transjakarta Travel Time Predictive Model - AI Engineer Technical Test #**



Repositori ini dikembangkan untuk memprediksi waktu tempuh (\*travel time\*) antar-segmen halte bus Transjakarta dengan memanfaatkan pendekatan kombinasi sekuensial dan tabular (\*Ensemble LSTM + XGBoost\*).



Model ini dirancang untuk mengatasi variansi tinggi akibat kemacetan Jakarta serta menangani isu kualitas data operasional (\*incomplete trips\* dan \*sparsity\*).



**## Struktur Repositori \& Berkas Penyerahan**

bagas-ruli-pandapotan\_ml-test/

│

├── README.md                   		             <-- Panduan orientasi proyek ini

├── Bagas Ruli Pandapotan\_Write Up Analisis.pdf              <-- Laporan strategi analitis dan visualisasi data

│

├── notebooks/

│   ├── Bagas\_Ruli\_Pandapotan\_Model\_Prediktif.ipynb	     <-- Notebook utama (Pipeline \& Model Training)

│   └── EDA\_Bagas\_Ruli\_Pandapotan.ipynb                      <-- Notebook pendukung visualisasi grafik EDA

│

└── models/

&#x20;   ├── xgb\_model.pkl                  <-- Bobot Model Tabular XGBoost

&#x20;   ├── lstm\_model.h5                  <-- Jaringan Saraf Sekuensial LSTM (Legacy format)

&#x20;   ├── meta\_model.pkl                 <-- Stacking Meta-Learner (Linear Regression)

&#x20;   └── scaler.pkl                     <-- RobustScaler untuk normalisasi fitur



**## Spesifikasi Lingkungan (Environment)**

Proyek ini dikembangkan penuh di lingkungan Google Colab menggunakan spesifikasi berikut:



Bahasa Pemrograman: Python 3.12+

Akselerator Perangkat Keras: T4 GPU (Diperlukan untuk mempercepat pelatihan LSTM)

Library Utama:



tensorflow >= 2.15.0 (Pembuatan arsitektur jaringan LSTM)

xgboost >= 2.0.0 (Gradient boosting untuk fitur tabular)

scikit-learn >= 1.4.0 (Preprocessing via RobustScaler, Meta-Learner, dan Evaluasi Metrik)

pandas, numpy, seaborn, matplotlib



**## Batasan Parameter \& Asumsi Ambang Batas (Threshold)**

**Deteksi Celah Perjalanan (is\_gap\_suspected)**: Ditetapkan bernilai 1 (True) jika selisih stop\_sequence yang berurutan dalam satu ID trip (trip\_id) bernilai lebih besar dari 1 (> 1). Untuk menjaga reliabilitas struktur sekuensial RNN, trip yang kehilangan data sekuensial secara masif (> 30%) dikeluarkan dari fase pelatihan model.



**Penanganan Sparsity Jam-Segmen**: Ditetapkan ambang batas frekuensi historis minimum $N = 10$. Kombinasi segmen-jam operasional yang memiliki data di bawah angka tersebut akan di-smoothing menggunakan metode M-Estimate (berbobot terhadap rata-rata global segmen lintas jam) untuk memitigasi bias akibat noise.



**Transformasi Target**: Nilai target traveling\_time\_sec ditransformasikan ke skala logaritma alami (np.log1p) sebelum masuk ke proses pelatihan untuk mereduksi efek skewness ekstrem dari pencilan macet total.



**## Cara Menjalankan Kode di Google Colab**

1. Pastikan telah mengubah jenis runtime ke T4 GPU di Google Colab (Runtime > Change runtime type > T4 GPU).

2\. Jika terjadi kendala circular import pada library JAX saat meng-import TensorFlow di Google Colab versi terbaru, jalankan perintah perintah pembaruan di sel paling atas: !pip install --upgrade jax jaxlib kemudian lakukan Restart Session.

3\. Unggah berkas dataset AI\_Engineer\_dataset.parquet ke direktori Google Drive.

4\. Sesuaikan path direktori pada sel pertama Notebook Utama (Bagas Ruli Pandapotan\_Model Prediktif.ipynb) agar mengarah tepat ke lokasi penyimpanan berkas .parquet tersebut di Drive.

5\. Jalankan sel kode secara sekuensial dari atas hingga bawah. Nilai akurasi final model akan otomatis tercetak di sel evaluasi paling bawah.

