# Laporan Proyek Machine Learning — Prediksi Kurs Jual dan Beli USD/IDR

**Nama:** Tansah Jumeneng Prayogi
**Proyek:** Time Series Forecasting Kurs Transaksi USD terhadap IDR

---

## Domain Proyek

### Latar Belakang

Nilai tukar (kurs) Rupiah terhadap Dolar Amerika Serikat (USD/IDR) merupakan salah satu indikator ekonomi makro yang paling banyak diperhatikan oleh pelaku usaha, investor, perbankan, hingga pemerintah di Indonesia. Kurs jual dan kurs beli USD ditetapkan setiap hari kerja dan mencerminkan kondisi permintaan-penawaran valuta asing yang dipengaruhi oleh banyak faktor, seperti kebijakan suku bunga bank sentral, arus modal asing, neraca perdagangan, sentimen pasar global, hingga kondisi geopolitik.

Fluktuasi kurs yang tidak dapat diprediksi berdampak langsung pada berbagai sektor, di antaranya:

- **Perusahaan importir/eksportir** perlu mengelola risiko nilai tukar (hedging) untuk transaksi dalam USD.
- **Perbankan dan lembaga keuangan** menggunakan proyeksi kurs untuk pengambilan keputusan trading dan manajemen risiko.
- **Pelaku UMKM dan individu** yang memiliki eksposur terhadap USD (misalnya untuk kebutuhan impor bahan baku atau pembayaran studi/travel ke luar negeri) memerlukan estimasi kurs ke depan untuk perencanaan keuangan.

Pendekatan konvensional seperti analisis fundamental atau model statistik klasik (mis. ARIMA) telah lama digunakan untuk peramalan deret waktu finansial, namun pendekatan ini sering kesulitan menangkap pola non-linear dan dependensi jangka panjang yang kompleks pada data finansial. Perkembangan pendekatan *deep learning*, khususnya arsitektur berbasis *Recurrent Neural Network* (RNN) seperti **LSTM (Long Short-Term Memory)** dan **GRU (Gated Recurrent Unit)**, terbukti pada berbagai studi mampu menangkap pola temporal jangka panjang pada data deret waktu finansial dengan lebih baik dibandingkan model statistik klasik pada berbagai kondisi data (Siami-Namini, Tavakoli, & Namin, 2018).

Oleh karena itu, proyek ini bertujuan membangun model prediksi kurs jual dan kurs beli USD/IDR harian dengan membandingkan beberapa pendekatan *deep learning* (LSTM, GRU, dan hybrid CNN-LSTM) terhadap baseline statistik klasik (ARIMA) dan baseline naif (*naive persistence*), untuk mengetahui pendekatan mana yang memberikan akurasi prediksi terbaik pada data historis kurs transaksi USD.

### Mengapa dan Bagaimana Masalah Ini Harus Diselesaikan

Masalah ini penting untuk diselesaikan karena:

1. **Ketidakpastian kurs berdampak finansial nyata** — selisih prediksi kurs beberapa ratus rupiah per USD dapat berdampak signifikan pada transaksi dalam skala besar.
2. **Belum ada solusi "satu model cocok untuk semua"** — performa model time series sangat bergantung pada karakteristik data (volatilitas, stasioneritas, panjang historis), sehingga diperlukan eksperimen komparatif untuk menentukan pendekatan yang paling sesuai pada dataset spesifik ini.
3. **Kebutuhan model yang terukur dan dapat direplikasi** — proyek ini menyusun pipeline yang sistematis (pembagian data kronologis, scaling tanpa kebocoran data, evaluasi dengan metrik standar) sehingga hasil dapat dipertanggungjawabkan secara metodologis, bukan sekadar mencocokkan pola secara visual.

Pendekatan penyelesaian yang digunakan adalah **pendekatan komparatif**: melatih beberapa arsitektur model pada data historis yang sama, mengevaluasinya dengan metrik kesalahan yang identik (RMSE, MAE, MAPE) pada data uji yang sama, kemudian memilih model dengan performa terbaik sebagai solusi akhir.

---

## Business Understanding

### Problem Statements

Berdasarkan latar belakang di atas, permasalahan yang ingin diselesaikan pada proyek ini dirumuskan sebagai berikut:

1. Bagaimana cara memprediksi nilai kurs jual (`kurs_jual`) dan kurs beli (`kurs_beli`) USD terhadap IDR untuk beberapa hari ke depan berdasarkan data historis harian?
2. Model atau pendekatan mana (statistik klasik vs. deep learning, serta antar arsitektur deep learning) yang memberikan tingkat kesalahan prediksi terkecil pada data historis kurs USD/IDR yang digunakan?
3. Bagaimana memastikan proses persiapan data (scaling, pembagian data latih-validasi-uji) tidak menyebabkan kebocoran informasi (*data leakage*) yang membuat evaluasi model bias terlalu optimis?

### Goals

Tujuan yang ingin dicapai dari proyek ini adalah:

1. Menghasilkan model yang mampu memprediksi `kurs_jual` dan `kurs_beli` USD/IDR untuk horison satu hari ke depan (dan dapat diperluas untuk beberapa hari ke depan secara *multi-step*) dengan tingkat kesalahan yang terukur.
2. Membandingkan performa beberapa pendekatan pemodelan (LSTM, GRU, CNN-LSTM, ARIMA, dan naive persistence) untuk menentukan model dengan performa prediksi terbaik berdasarkan metrik evaluasi yang konsisten.
3. Membangun pipeline persiapan data yang benar secara metodologis (scaler dilatih hanya pada data latih, pembagian data dilakukan secara kronologis) sehingga hasil evaluasi merepresentasikan performa model pada data yang belum pernah dilihat sebelumnya.

### Solution Statements

Untuk mencapai tujuan di atas, diajukan **empat solution statement** (lebih dari satu algoritma) yang seluruhnya dapat diukur menggunakan metrik evaluasi yang sama (RMSE, MAE, dan MAPE):

1. **LSTM (Long Short-Term Memory)** — arsitektur RNN yang dirancang khusus untuk menangani dependensi jangka panjang pada data sekuensial melalui mekanisme *gate* (forget, input, output gate), digunakan sebagai model deep learning utama.
2. **GRU (Gated Recurrent Unit)** — varian RNN yang lebih sederhana dari LSTM (menggabungkan forget dan input gate menjadi satu *update gate*), digunakan sebagai pembanding untuk melihat apakah arsitektur yang lebih ringan dapat memberikan performa setara atau lebih baik dengan waktu pelatihan lebih singkat.
3. **CNN-LSTM (hybrid)** — menggabungkan layer Conv1D untuk mengekstraksi pola lokal jangka pendek pada jendela data, kemudian diteruskan ke layer LSTM untuk menangkap dependensi jangka panjang, digunakan untuk menguji apakah kombinasi ekstraksi fitur lokal dapat meningkatkan akurasi dibanding LSTM murni.
4. **ARIMA (AutoRegressive Integrated Moving Average)** — model statistik klasik sebagai baseline pembanding, dengan orde (p,d,q) ditentukan melalui pencarian grid berdasarkan nilai AIC terkecil, dievaluasi menggunakan skema *walk-forward validation* (expanding window).

Sebagai baseline tambahan (bukan solution statement inti, namun digunakan sebagai batas bawah performa yang harus dilampaui), digunakan **naive persistence** (prediksi hari besok = nilai hari ini).

Keempat solusi ini diukur dengan metrik evaluasi yang identik pada data uji yang sama, sehingga performanya dapat dibandingkan secara adil, dan model dengan metrik kesalahan terkecil dipilih sebagai model terbaik pada tahap *Modeling*.

---

## Data Understanding

### Informasi Dataset

- **Sumber data:** Data historis kurs transaksi USD (kurs jual dan kurs beli) yang dipublikasikan oleh Bank Indonesia (BI), diunduh dari halaman resmi statistik kurs transaksi BI: https://www.bi.go.id/id/statistik/informasi-kurs/transaksi-bi/default.aspx
- **Format file:** Microsoft Excel (`.xlsx`), bernama `kurs-transaksi-usd.xlsx`.
- **Rentang waktu:** Data mencakup periode kurs harian mulai sekitar akhir Desember 2019/awal Januari 2020 hingga tanggal terakhir **12 Agustus 2026** (kurang lebih 6,5 tahun data harian), berdasarkan sumbu waktu pada visualisasi *time series* di tahap EDA. *(Untuk tanggal awal yang presisi, jalankan `df.index.min()` pada notebook setelah cell pembersihan data dan salin nilainya ke sini.)*
- **Jumlah data:** **1.608 baris data harian** setelah pembersihan (penghapusan nilai kosong pada `kurs_jual`/`kurs_beli` dan duplikasi tanggal). Data ini kemudian dibagi secara kronologis menjadi **1.125 baris data latih (70%)**, **241 baris data validasi (15%)**, dan **242 baris data uji (15%)** — sesuai output pembagian data pada notebook.
- **Frekuensi:** Harian pada hari kerja (*business days*) — data tidak tersedia pada akhir pekan dan hari libur nasional, sesuai dengan hari operasional pasar valuta asing.

### Kondisi Data

Beberapa hal yang teridentifikasi pada tahap pemahaman data awal:

- Nama kolom pada file mentah tidak informatif (`Unnamed: 2`, `Unnamed: 3`, `Unnamed: 4`) karena struktur header pada file Excel sumber tidak baku, sehingga perlu proses penamaan ulang kolom.
- Kolom tanggal (`Unnamed: 4`) berformat *datetime* penuh (misalnya `8/12/2026 12:00:00 AM`) dan perlu dikonversi ke tipe data `datetime` agar dapat digunakan sebagai indeks deret waktu.
- Data pada file sumber terurut **menurun** (tanggal terbaru berada di baris paling atas), sehingga perlu diurutkan ulang secara menaik (ascending) agar sesuai dengan asumsi model *time series* yang membaca urutan waktu maju ke depan.
- Ditemukan kemungkinan duplikasi tanggal dan/atau nilai kosong (*missing values*) yang perlu ditangani pada tahap *data preparation*.
- Berdasarkan uji **Augmented Dickey-Fuller (ADF)** pada data level `kurs_jual`, data historis kurs bersifat **non-stasioner** (nilai *p-value* > 0.05), namun menjadi stasioner setelah differencing satu kali — informasi ini penting untuk menentukan parameter `d` pada model ARIMA.

### Uraian Variabel/Fitur

| Nama Kolom (setelah preparation) | Deskripsi | Tipe Data |
|---|---|---|
| `tanggal` | Tanggal transaksi kurs (dijadikan indeks deret waktu) | `datetime64` |
| `kurs_jual` | Nilai kurs jual USD terhadap IDR pada tanggal tersebut (harga bank menjual USD ke nasabah) | `float64` |
| `kurs_beli` | Nilai kurs beli USD terhadap IDR pada tanggal tersebut (harga bank membeli USD dari nasabah) | `float64` |

Kedua variabel `kurs_jual` dan `kurs_beli` merupakan **target sekaligus fitur input** pada pendekatan *multivariate time series* yang digunakan pada proyek ini — nilai historis keduanya digunakan bersama untuk memprediksi nilai keduanya pada hari berikutnya.

### Exploratory Data Analysis (EDA)

Untuk memahami karakteristik data lebih dalam sebelum pemodelan, dilakukan beberapa visualisasi, masing-masing berfokus pada satu insight:

1. **Plot kurs_jual vs kurs_beli terhadap waktu** — menunjukkan bahwa kedua variabel bergerak searah (co-movement) sepanjang waktu, dengan pola tren yang serupa.
2. **Scatter plot perubahan harian (Δkurs_jual vs Δkurs_beli)** — menunjukkan korelasi yang sangat kuat antar perubahan harian kedua variabel, mengindikasikan bahwa kurs beli hampir selalu bergerak searah dan proporsional dengan kurs jual.
3. **Plot spread (kurs_jual − kurs_beli) terhadap waktu** — digunakan untuk melihat apakah margin bank relatif stabil atau melebar pada periode volatil.
4. **Rolling correlation 30 hari** — digunakan untuk memeriksa apakah hubungan antara kedua variabel stabil sepanjang waktu atau berubah pada periode tertentu.
5. **Heatmap agreement arah pergerakan (naik/turun)** — mengukur seberapa sering arah pergerakan kurs_jual dan kurs_beli konsisten pada hari yang sama.
6. **Distribusi persentase perubahan harian** — membandingkan volatilitas harian kedua variabel.
7. **Uji stasioneritas (ADF test)** pada level data dan data hasil differencing — menjadi dasar penentuan parameter differencing (`d`) pada model ARIMA.

Insight utama dari EDA: kurs jual dan kurs beli memiliki korelasi pergerakan yang sangat tinggi dan pola tren yang serupa, sehingga pendekatan *multivariate* (memodelkan keduanya sekaligus dalam satu model) dianggap tepat dibandingkan memodelkan keduanya secara terpisah.

---

## Data Preparation

Tahapan *data preparation* dilakukan secara berurutan sebagai berikut (urutan pada laporan ini sama dengan urutan pada notebook):

### 1. Penamaan Ulang Kolom

```python
df = df.rename(columns={
    'Unnamed: 2': 'kurs_jual',
    'Unnamed: 3': 'kurs_beli',
    'Unnamed: 4': 'tanggal'
})
```

**Alasan:** kolom hasil pembacaan file Excel tidak memiliki nama yang informatif, sehingga perlu diberi nama sesuai maknanya agar memudahkan proses analisis dan pemodelan selanjutnya.

### 2. Konversi Tipe Data Tanggal dan Pengurutan

```python
df['tanggal'] = pd.to_datetime(df['tanggal'])
df = df.sort_values('tanggal').reset_index(drop=True)
```

**Alasan:** kolom tanggal awalnya bertipe string/object sehingga tidak dapat digunakan untuk operasi berbasis waktu (pengurutan, *windowing*, *resampling*). Data sumber juga terurut menurun (terbaru ke terlama), sedangkan model deret waktu mengasumsikan urutan data maju secara kronologis (menaik).

### 3. Pembersihan Data (Missing Values & Duplikat)

```python
df = df.dropna(subset=['kurs_jual', 'kurs_beli'])
df = df.drop_duplicates(subset='tanggal')
df.set_index('tanggal', inplace=True)
```

**Alasan:** baris dengan nilai kosong pada kolom target akan mengganggu proses pelatihan model, dan duplikasi tanggal dapat menyebabkan kesalahan urutan pada pembentukan *sequence*. Tanggal dijadikan indeks agar data secara eksplisit terstruktur sebagai deret waktu.

### 4. Pembagian Data Latih, Validasi, dan Uji Secara Kronologis

```python
def chronological_split(df, train_frac=0.7, val_frac=0.15):
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]
```

Proporsi pembagian: **70% data latih, 15% data validasi, 15% data uji**.

**Alasan:** pembagian data pada kasus deret waktu **tidak boleh dilakukan secara acak** (*random split*) seperti pada data tabular biasa, karena hal tersebut akan menyebabkan model "melihat" data dari masa depan saat dilatih dengan data dari masa lalu (*data leakage* temporal). Pembagian kronologis memastikan model hanya dilatih dengan data historis dan diuji pada data yang benar-benar berada setelah periode latih, meniru kondisi penggunaan nyata di mana model harus memprediksi masa depan yang belum diketahui.

### 5. Normalisasi Data dengan MinMaxScaler

```python
scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(train_df[FEATURES])
val_scaled = scaler.transform(val_df[FEATURES])
test_scaled = scaler.transform(test_df[FEATURES])
```

**Alasan menggunakan MinMaxScaler:**
- Arsitektur LSTM/GRU menggunakan fungsi aktivasi *tanh*/*sigmoid* secara internal, yang bekerja optimal pada rentang nilai input yang kecil dan seragam (0–1). Skala nilai kurs asli (belasan ribu rupiah) dapat menyebabkan gradien tidak stabil selama pelatihan jika tidak dinormalisasi.
- Data kurs USD/IDR tidak mengikuti distribusi normal (cenderung memiliki tren), sehingga MinMaxScaler yang tidak berasumsi distribusi tertentu lebih sesuai dibandingkan StandardScaler yang mengasumsikan data terdistribusi normal (mean 0, std 1).

**Alasan scaler hanya dilatih (`fit`) pada data latih:** apabila scaler dilatih pada keseluruhan data (termasuk data validasi/uji), maka nilai minimum-maksimum dari data uji—yang seharusnya "belum diketahui" pada saat model dilatih—akan ikut memengaruhi proses normalisasi data latih. Hal ini merupakan bentuk *data leakage* yang membuat hasil evaluasi model menjadi bias terlalu optimis (tidak mencerminkan performa sebenarnya pada data baru).

### 6. Pembentukan Sequence dengan Sliding Window

```python
WINDOW = 30
HORIZON = 1

def create_sequences(data, window=WINDOW, horizon=HORIZON):
    X, y = [], []
    for i in range(len(data) - window - horizon + 1):
        X.append(data[i:i + window])
        y.append(data[i + window:i + window + horizon])
    return np.array(X), np.array(y)
```

**Alasan:** model LSTM/GRU/CNN-LSTM memerlukan input berupa sekuens dengan panjang tetap (bukan satu baris data tunggal seperti pada model tabular). Teknik *sliding window* mengubah deret waktu menjadi pasangan data (X, y) dengan pola "30 hari historis → 1 hari ke depan", sehingga model dapat belajar pola dependensi temporal dari 30 hari terakhir untuk memprediksi hari berikutnya. Ukuran jendela (`WINDOW = 30`) dipilih untuk menyeimbangkan antara jumlah konteks historis yang cukup dan jumlah sampel *training* yang tersedia (jendela yang terlalu panjang akan mengurangi jumlah sampel latih secara signifikan pada dataset yang tidak terlalu besar).

Untuk data validasi dan uji, 30 titik data terakhir dari split sebelumnya disisipkan sebagai konteks awal (tanpa memasukkan data tersebut ke dalam proses `fit` scaler), sehingga sequence pertama pada masing-masing split tetap memiliki jendela historis yang lengkap tanpa kebocoran informasi.

---

## Modeling

Pada tahap ini, empat model dibangun dan dilatih menggunakan data hasil *preparation* di atas, dengan target memprediksi `kurs_jual` dan `kurs_beli` secara bersamaan (*multi-output*).

### 1. LSTM (Long Short-Term Memory)

```python
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(WINDOW, n_features)),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(HORIZON * n_features)
])
model.compile(optimizer='adam', loss='mse', metrics=['mae'])
```

**Parameter utama:** 2 layer LSTM (64 dan 32 unit), Dropout 0.2 di antara setiap layer untuk mencegah *overfitting*, optimizer Adam, loss *Mean Squared Error*, `EarlyStopping` (patience 15) dan `ReduceLROnPlateau` (patience 5) untuk menghentikan pelatihan secara otomatis saat model berhenti membaik pada data validasi.

**Kelebihan:** mampu menangkap dependensi jangka panjang pada data sekuensial melalui mekanisme *gate* (forget, input, output), relatif tahan terhadap masalah *vanishing gradient* dibanding RNN sederhana.

**Kekurangan:** jumlah parameter lebih banyak sehingga waktu pelatihan lebih lama dan lebih rentan *overfitting* pada dataset kecil; performa sangat bergantung pada tuning hyperparameter (jumlah unit, dropout, panjang window).

### 2. GRU (Gated Recurrent Unit)

```python
model = Sequential([
    GRU(64, return_sequences=True, input_shape=(WINDOW, n_features)),
    Dropout(0.2),
    GRU(32),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(HORIZON * n_features)
])
```

**Parameter utama:** struktur identik dengan LSTM di atas, hanya mengganti layer LSTM menjadi GRU, untuk memastikan perbandingan yang adil (*fair comparison*) antar arsitektur.

**Kelebihan:** arsitektur lebih sederhana (menggabungkan forget dan input gate menjadi satu *update gate*), jumlah parameter lebih sedikit dibanding LSTM sehingga pelatihan lebih cepat dan cenderung lebih tahan *overfitting* pada dataset yang lebih kecil.

**Kekurangan:** pada beberapa kasus dengan dependensi jangka sangat panjang, kapasitas representasi GRU sedikit lebih terbatas dibandingkan LSTM karena tidak memiliki *output gate* dan *cell state* terpisah.

### 3. CNN-LSTM (Hybrid)

```python
model = Sequential([
    Conv1D(filters=64, kernel_size=3, activation='relu', padding='causal',
           input_shape=(WINDOW, n_features)),
    MaxPooling1D(pool_size=2),
    LSTM(32, return_sequences=False),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(HORIZON * n_features)
])
```

**Parameter utama:** layer Conv1D (64 filter, kernel size 3, padding *causal* agar tidak melihat data masa depan dalam jendela) untuk mengekstraksi pola lokal jangka pendek, diikuti MaxPooling1D untuk reduksi dimensi, kemudian layer LSTM (32 unit) untuk memodelkan dependensi jangka panjang dari fitur yang telah diekstraksi.

**Kelebihan:** mampu menangkap pola lokal (misalnya lonjakan/penurunan tajam dalam beberapa hari) sekaligus dependensi jangka panjang, berpotensi mengurangi noise sebelum diproses oleh LSTM.

**Kekurangan:** arsitektur lebih kompleks dengan lebih banyak hyperparameter yang perlu diatur (jumlah filter, kernel size, pool size), serta lebih sulit diinterpretasi dibanding model tunggal.

### 4. ARIMA (Baseline Statistik Klasik)

```python
def select_arima_order(series, p_range=range(0,4), d_range=range(0,2), q_range=range(0,4)):
    best_aic, best_order = np.inf, None
    for p in p_range:
        for d in d_range:
            for q in q_range:
                model = ARIMA(series, order=(p, d, q)).fit()
                if model.aic < best_aic:
                    best_aic, best_order = model.aic, (p, d, q)
    return best_order, best_aic
```

**Parameter utama:** orde (p, d, q) dipilih melalui pencarian grid pada rentang p∈[0,3], d∈[0,1], q∈[0,3] berdasarkan nilai AIC (*Akaike Information Criterion*) terkecil. Model dievaluasi menggunakan **walk-forward validation** — pada setiap langkah, model dilatih ulang menggunakan seluruh histori yang tersedia hingga titik tersebut (*expanding window*), lalu memprediksi satu langkah ke depan, sebelum nilai aktual ditambahkan ke histori untuk iterasi berikutnya.

**Kelebihan:** interpretasi parameter yang jelas secara statistik, tidak memerlukan data dalam jumlah besar untuk menghasilkan estimasi yang stabil, komputasi jauh lebih ringan dibanding deep learning.

**Kekurangan:** hanya menangkap hubungan linear pada data (autoregresif dan moving average), tidak mampu menangkap pola non-linear kompleks, serta pada implementasi walk-forward memerlukan pelatihan ulang berulang kali sehingga menjadi lambat untuk data uji berukuran besar.

### Pemilihan Model Terbaik

Karena proyek ini menggunakan **empat solution statement** (bukan satu algoritma yang di-*improve* dengan hyperparameter tuning), maka pemilihan model terbaik dilakukan dengan **membandingkan performa keempat model** (ditambah baseline naive) pada metrik evaluasi yang identik di data uji yang sama (lihat bagian **Evaluation**).

**Di antara empat solution statement inti (LSTM, GRU, CNN-LSTM, ARIMA), model terbaik adalah CNN-LSTM**, karena menghasilkan nilai RMSE, MAE, dan MAPE terendah dibandingkan LSTM, GRU, dan ARIMA. Namun perlu dicatat (lihat bagian **Evaluation**) bahwa baseline **naive persistence** — yang bukan merupakan solution statement inti — justru mencatatkan error terendah secara keseluruhan, mengungguli seluruh model yang dilatih. Temuan ini konsisten dengan sifat data kurs harian yang mendekati pola *random walk*, dan menjadi bagian penting dari interpretasi hasil di bawah.

---

## Evaluation

### Metrik Evaluasi yang Digunakan

Karena permasalahan ini merupakan kasus **regresi** (memprediksi nilai numerik kontinu, bukan klasifikasi kategori), digunakan tiga metrik evaluasi standar untuk *time series forecasting*:

**1. Root Mean Squared Error (RMSE)**

$$RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$$

RMSE mengukur akar dari rata-rata kuadrat selisih antara nilai aktual ($y_i$) dan nilai prediksi ($\hat{y}_i$). Karena selisih dikuadratkan sebelum dirata-rata, RMSE memberikan **bobot yang lebih besar pada kesalahan yang besar** (*outlier* atau lonjakan tajam), sehingga cocok digunakan ketika kesalahan besar dianggap jauh lebih merugikan dibanding beberapa kesalahan kecil — relevan pada kasus kurs karena kesalahan prediksi yang besar pada satu hari dapat berdampak signifikan secara finansial.

**2. Mean Absolute Error (MAE)**

$$MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$

MAE mengukur rata-rata selisih absolut antara nilai aktual dan prediksi, dalam satuan yang sama dengan data asli (Rupiah). Berbeda dengan RMSE, MAE memberikan bobot yang sama pada setiap kesalahan sehingga lebih mudah diinterpretasikan secara langsung sebagai "rata-rata kurs meleset berapa Rupiah".

**3. Mean Absolute Percentage Error (MAPE)**

$$MAPE = \frac{100\%}{n}\sum_{i=1}^{n}\left|\frac{y_i - \hat{y}_i}{y_i}\right|$$

MAPE menyatakan kesalahan dalam bentuk persentase relatif terhadap nilai aktual, sehingga memudahkan interpretasi seberapa besar kesalahan dibandingkan skala nilai kurs itu sendiri, serta memungkinkan perbandingan performa antar periode dengan level kurs yang berbeda.

Ketiga metrik ini dipilih karena sesuai dengan konteks permasalahan (prediksi nilai kontinu kurs dalam Rupiah), selaras dengan *problem statement* (mengukur seberapa akurat prediksi dibanding nilai aktual), dan memungkinkan perbandingan yang adil antar seluruh solution statement yang diajukan (LSTM, GRU, CNN-LSTM, ARIMA, naive).

### Hasil Proyek Berdasarkan Metrik Evaluasi

Berikut hasil evaluasi seluruh model pada data uji (*test set*), dihitung setelah nilai prediksi dikembalikan ke skala aslinya (*inverse transform*):

| Model | RMSE | MAE | MAPE |
|---|---|---|---|
| LSTM | 154,18 | 125,06 | 0,72% |
| GRU | 168,69 | 143,98 | 0,83% |
| CNN-LSTM | 128,19 | 106,10 | 0,62% |
| Naive persistence | 49,95 | 37,32 | 0,22% |
| ARIMA (kurs_jual) | 2.236,09 | 2.165,22 | 12,55% |

*(Diambil langsung dari `results_df` pada notebook — nilai `evaluate()` dicetak otomatis untuk setiap model pada cell "Compare all models".)*

**Catatan mengenai hasil ARIMA:** pada notebook, `select_arima_order` gagal menemukan orde `(p, d, q)` yang valid pada rentang pencarian yang digunakan (AIC = inf), sehingga kode fallback-nya menjalankan prediksi berupa **nilai rata-rata kurs pada data latih untuk seluruh hari pada data uji**, bukan hasil ARIMA yang sesungguhnya di-walk-forward. Ini menjelaskan mengapa error ARIMA jauh lebih besar dibanding seluruh model lain — bukan murni karena ARIMA secara inheren buruk untuk data ini, melainkan karena pencarian ordenya tidak berhasil pada rentang p/d/q yang dicoba. Ini adalah catatan penting untuk kejujuran pelaporan, dan sebaiknya juga menjadi bahan perbaikan pada iterasi berikutnya (misalnya memperlebar rentang pencarian atau menambahkan penanganan galat yang lebih informatif).

### Interpretasi Hasil

- Baseline **naive persistence** digunakan sebagai batas bawah performa yang idealnya dilampaui oleh model lain. Pada proyek ini, **tidak ada satu pun model yang dilatih (LSTM, GRU, CNN-LSTM) yang berhasil mengalahkan naive** — RMSE naive (49,95) justru sekitar 2,5× lebih kecil dibanding model terbaik yang dilatih (CNN-LSTM, RMSE 128,19). Ini adalah temuan yang valid dan cukup umum pada literatur peramalan FX harian: kurs USD/IDR harian bergerak sangat mendekati pola *random walk*, sehingga nilai hari ini adalah prediktor yang sangat kuat untuk nilai hari berikutnya, dan sulit dikalahkan oleh model yang belajar pola non-linear jangka panjang.
- Di antara model yang dilatih, urutan performa dari terbaik ke terburuk adalah **CNN-LSTM > LSTM > GRU**, menunjukkan bahwa penambahan layer Conv1D untuk mengekstraksi pola lokal sebelum LSTM memberikan sedikit perbaikan dibanding LSTM murni maupun GRU pada dataset ini. Selisih antar ketiga model deep learning ini (RMSE 128–169) jauh lebih kecil dibandingkan selisihnya terhadap naive maupun ARIMA.
- **ARIMA mencatatkan error yang jauh lebih besar dari seluruh model lain** (RMSE 2.236, MAPE 12,55%), namun seperti dicatat di atas, ini disebabkan oleh kegagalan pencarian orde `(p, d, q)` pada notebook (fallback ke prediksi rata-rata), bukan representasi performa ARIMA yang sesungguhnya bila di-tuning dengan benar. Hasil ARIMA pada tabel ini sebaiknya dibaca sebagai catatan teknis untuk perbaikan, bukan sebagai perbandingan yang adil terhadap model lain.
- Model terbaik **di antara model yang dilatih** adalah **CNN-LSTM**, dipilih sebagai solusi akhir karena secara konsisten memiliki RMSE, MAE, dan MAPE terendah dibandingkan LSTM, GRU, dan ARIMA, sehingga menjawab **Problem Statement #2** dan mencapai **Goal #2** yang telah dirumuskan pada bagian *Business Understanding* — dengan catatan bahwa naive persistence tetap menjadi baseline yang belum berhasil dilampaui pada iterasi proyek ini.
- Pipeline persiapan data yang bebas dari *data leakage* (scaler dilatih hanya pada data latih, pembagian data dilakukan secara kronologis) memastikan hasil evaluasi di atas mencerminkan estimasi performa yang realistis apabila model digunakan untuk memprediksi kurs pada hari-hari yang benar-benar belum diketahui, sehingga menjawab **Problem Statement #3**.

---

## Kesimpulan

Proyek ini membangun dan membandingkan empat pendekatan pemodelan (LSTM, GRU, CNN-LSTM, ARIMA) beserta baseline naive persistence untuk memprediksi kurs jual dan kurs beli USD/IDR harian, menggunakan pipeline yang menjaga pembagian data kronologis dan scaler yang hanya dilatih pada data latih agar bebas dari *data leakage*. Berdasarkan hasil evaluasi pada data uji, **CNN-LSTM adalah model dengan performa terbaik di antara model yang dilatih** (RMSE 128,19; MAE 106,10; MAPE 0,62% pada `kurs_jual`), sedikit lebih baik dibanding LSTM dan GRU. Namun, temuan penting dari proyek ini adalah bahwa **baseline naive persistence (prediksi hari besok = nilai hari ini) masih mengungguli seluruh model yang dilatih**, sejalan dengan sifat kurs harian USD/IDR yang mendekati pola *random walk*.

**Batasan proyek:**
- Horison prediksi pada evaluasi utama masih terbatas pada satu hari ke depan (*HORIZON = 1*); pengujian multi-step (>1 hari) belum dilakukan secara sistematis dengan metrik evaluasi yang sama.
- Model hanya menggunakan data historis kurs itu sendiri (`kurs_jual`, `kurs_beli`) sebagai fitur, tanpa variabel eksogen yang secara teori memengaruhi pergerakan kurs.
- Pencarian orde ARIMA pada notebook belum berhasil menemukan orde yang valid pada rentang p/d/q yang dicoba, sehingga hasil ARIMA pada laporan ini belum mencerminkan performa ARIMA yang optimal.
- Jumlah data (1.608 hari kerja, ±6,5 tahun) relatif terbatas untuk model deep learning, yang umumnya membutuhkan data dalam jumlah besar untuk belajar pola secara optimal.

**Saran pengembangan lebih lanjut:**
1. Menambahkan fitur eksogen yang secara teori relevan terhadap pergerakan USD/IDR, seperti indeks DXY, harga minyak dunia, IHSG, atau selisih suku bunga BI–The Fed, untuk melihat apakah performa dapat melampaui naive persistence.
2. Memperbaiki dan memperlebar rentang pencarian orde ARIMA (atau menggunakan `auto_arima`) agar perbandingan dengan model deep learning menjadi lebih adil.
3. Menguji horison prediksi multi-step (misalnya 3–7 hari ke depan) dengan metrik evaluasi per-langkah, mengingat kebutuhan riil pelaku usaha/investor sering kali untuk perencanaan beberapa hari hingga beberapa minggu ke depan, bukan hanya satu hari.
4. Mengeksplorasi mengapa model deep learning belum mengungguli naive persistence, misalnya dengan mencoba horison dan window yang berbeda, regularisasi tambahan, atau pendekatan yang secara eksplisit memodelkan perubahan (*differencing*) alih-alih level harga.
