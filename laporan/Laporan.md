# Bab 1. Pendahuluan

## 1.1. Pemahaman Dataset

Eksperimen pada tugas besar ini menggunakan dua dataset yang telah disediakan, dipilih
untuk mewakili dua kondisi klasifikasi yang berbeda: satu dataset dengan kondisi
*binary-class* dan satu dataset dengan kondisi *multi-class*. Pemilihan dua dataset
dengan karakteristik berbeda bertujuan agar model ANN yang dibangun diuji pada dua
permasalahan yang tidak identik, sehingga kemampuan generalisasi arsitektur dapat
diamati secara lebih menyeluruh.

Seluruh dataset yang disediakan berbentuk **data tabular** (data tersusun dalam baris
dan kolom), bukan data gambar. Karena itu arsitektur yang digunakan adalah
*Multilayer Perceptron* (MLP) dengan layer `Dense`. Arsitektur *Convolutional Neural
Network* (CNN) tidak digunakan karena CNN dirancang untuk mengekstraksi pola spasial
dari data berbentuk grid seperti piksel gambar, sedangkan pada dataset ini fitur sudah
berupa nilai numerik yang telah diekstraksi sebelumnya.

### 1.1.1. Dataset Binary-class: CDC Diabetes Health Indicators

Dataset ini berasal dari *Behavioral Risk Factor Surveillance System* (BRFSS) tahun
2015 yang dikumpulkan oleh *Centers for Disease Control and Prevention* (CDC), Amerika
Serikat. Setiap baris merepresentasikan satu responden survei kesehatan, dan setiap
kolom merupakan indikator kesehatan atau demografi responden.

| Karakteristik | Nilai |
|---|---|
| Jumlah sampel | 253.680 baris |
| Jumlah kolom | 22 kolom |
| Jumlah fitur | 21 fitur |
| Kolom target | `Diabetes_binary` |
| Missing value | 0 |
| Tipe fitur | Seluruhnya numerik |

Kolom target `Diabetes_binary` hanya memiliki dua nilai, yaitu `0` untuk responden
yang tidak menderita diabetes dan `1` untuk responden yang menderita diabetes. Dengan
demikian dataset ini merupakan kasus **binary-class**.

Fitur-fitur pada dataset ini sebagian besar berupa indikator biner (bernilai 0 atau 1),
seperti `HighBP` (tekanan darah tinggi), `HighChol` (kolesterol tinggi), `Smoker`,
`Stroke`, dan `HeartDiseaseorAttack`. Beberapa fitur lain berupa nilai ordinal, seperti
`GenHlth` (persepsi kesehatan umum, skala 1--5), `Age` (kelompok usia, skala 1--13), dan
`Education` (tingkat pendidikan, skala 1--6). Hanya `BMI`, `MentHlth`, dan `PhysHlth`
yang bersifat kontinu.

**Pemilihan varian berkas.** Sumber dataset ini menyediakan tiga varian berkas, yaitu
`diabetes_binary` (253.680 baris), `diabetes_binary_5050split` (70.692 baris), dan
`diabetes_012` (253.680 baris, tiga kelas). Varian yang dipakai pada eksperimen ini
adalah `diabetes_binary` tanpa pengurangan sampel.

Varian `diabetes_binary_5050split` sengaja tidak dipakai. Berkas tersebut merupakan
subset dari varian penuh yang telah diseimbangkan secara paksa: seluruh 35.346 kasus
diabetes dipertahankan, lalu ditambahkan 35.346 kasus tidak diabetes yang diambil acak,
sehingga proporsinya menjadi 50:50. Pemakaian berkas itu akan menghilangkan kondisi
ketidakseimbangan kelas yang justru menjadi objek kajian pada Bab 3.1.3, sekaligus
membuat perbandingan dengan dan tanpa bobot kelas menjadi tidak bermakna. Selain itu,
data latih berkurang sekitar 72% tanpa menambah informasi baru. Varian `diabetes_012`
juga tidak dipakai karena targetnya terdiri atas tiga kelas, sedangkan eksperimen ini
membutuhkan satu dataset dengan kondisi *binary-class*.

**Distribusi kelas.** Dataset ini sangat tidak seimbang (*imbalanced*):

| Kelas | Keterangan | Jumlah | Persentase |
|---|---|---|---|
| 0 | Tidak diabetes | 218.334 | 86,07% |
| 1 | Diabetes | 35.346 | 13,93% |

Ketidakseimbangan dengan rasio sekitar 6:1 ini menjadi permasalahan utama pada dataset
ini. Sebuah model yang selalu menebak kelas mayoritas ("tidak diabetes") akan memperoleh
akurasi 86,07% tanpa mempelajari pola apa pun. Angka akurasi semacam itu menyesatkan,
sehingga pemilihan metrik evaluasi dan strategi penanganan ketidakseimbangan menjadi
bagian penting dari eksperimen ini.

![Distribusi kelas dataset CDC Diabetes](../output/figures/dist_diabetes.png)

Dengan demikian, distribusi 86,07 : 13,93 yang ditampilkan di atas adalah distribusi
asli dataset, bukan hasil rekayasa penyeimbangan.

### 1.1.2. Dataset Multi-class: Dry Bean Dataset

Dataset ini berisi hasil pengukuran geometris dari citra biji kacang kering. Meskipun
data aslinya berasal dari foto, dataset yang disediakan **bukan** berupa gambar, melainkan
fitur numerik hasil ekstraksi bentuk. Setiap baris merepresentasikan satu biji kacang,
dan setiap kolom merupakan ukuran geometris biji tersebut.

| Karakteristik | Nilai |
|---|---|
| Jumlah sampel | 13.611 baris |
| Jumlah kolom | 17 kolom |
| Jumlah fitur | 16 fitur |
| Kolom target | `Class` |
| Missing value | 0 |
| Jumlah kelas | 7 kelas |

Kolom target `Class` berisi nama jenis kacang dalam bentuk teks. Terdapat tujuh jenis
kacang yang berbeda, sehingga dataset ini merupakan kasus **multi-class**.

Fitur-fitur pada dataset ini merupakan hasil pengukuran bentuk biji, antara lain `Area`
(luas area biji), `Perimeter` (keliling), `MajorAxisLength` dan `MinorAxisLength`
(panjang sumbu mayor dan minor), `Eccentricity` (tingkat kelonjongan), `ConvexArea`
(luas selubung cembung), `Extent`, `Solidity`, serta empat *shape factor* yang merupakan
rasio antar ukuran.

**Distribusi kelas.** Dataset ini juga tidak seimbang, meskipun tidak seekstrem dataset
pertama:

| Kelas | Jumlah | Persentase |
|---|---|---|
| DERMASON | 3.546 | 26,05% |
| SIRA | 2.636 | 19,37% |
| SEKER | 2.027 | 14,89% |
| HOROZ | 1.928 | 14,16% |
| CALI | 1.630 | 11,98% |
| BARBUNYA | 1.322 | 9,71% |
| BOMBAY | 522 | 3,84% |

Kelas terbesar (DERMASON) memiliki jumlah sampel hampir tujuh kali lipat kelas terkecil
(BOMBAY).

![Distribusi kelas dataset Dry Bean](../output/figures/dist_dry_bean.png)

### 1.1.3. Perbandingan Karakteristik Kedua Dataset

| Aspek | CDC Diabetes | Dry Bean |
|---|---|---|
| Kondisi klasifikasi | Binary-class | Multi-class |
| Jumlah sampel | 253.680 | 13.611 |
| Jumlah fitur | 21 | 16 |
| Jumlah kelas | 2 | 7 |
| Rasio kelas | 86,07 : 13,93 | 26,05 : 3,84 |
| Jenis fitur | Biner, ordinal, kontinu | Kontinu |
| Tingkat kesulitan | Tinggi (kelas tumpang tindih) | Sedang (ciri geometris jelas) |

Perbedaan yang paling mencolok terletak pada sifat fiturnya. Pada dataset Dry Bean,
setiap jenis kacang memiliki ukuran geometris yang khas sehingga kelas relatif mudah
dipisahkan. Sebaliknya, pada dataset Diabetes, dua responden dengan nilai BMI, tekanan
darah, dan usia yang sama dapat memiliki status diabetes yang berbeda, sehingga batas
antar kelas tidak dapat dipisahkan secara sempurna oleh fitur yang tersedia.

## 1.2. Pemrosesan Awal Dataset

Tahap pemrosesan awal dilakukan agar data siap digunakan oleh model ANN. Terdapat tiga
langkah utama yang diterapkan pada kedua dataset: pemisahan fitur dan target, pembagian
data latih dan data uji, serta standardisasi fitur. Pada dataset binary ditambahkan satu
langkah khusus berupa perhitungan bobot kelas.

### 1.2.1. Pemeriksaan Kualitas Data

Langkah pertama adalah memastikan data tidak mengandung nilai kosong dan seluruh fitur
bertipe numerik. Pemeriksaan dilakukan dengan menghitung total sel kosong menggunakan
`isna().sum().sum()` dan memeriksa keberadaan kolom non-numerik menggunakan
`select_dtypes(exclude="number")`.

| Dataset | Missing value | Fitur non-numerik |
|---|---|---|
| CDC Diabetes | 0 | Tidak ada |
| Dry Bean | 0 | Tidak ada |

Hasil ini menunjukkan bahwa tidak diperlukan penanganan nilai kosong (*imputation*)
maupun pengodean variabel kategorikal pada fitur. Satu-satunya kolom non-numerik adalah
kolom target pada dataset Dry Bean, yang ditangani secara terpisah melalui *label
encoding*.

### 1.2.2. Pemisahan Fitur dan Target

Fitur dan target dipisahkan menjadi dua variabel berbeda. Fitur disimpan pada variabel
`X` dan target pada variabel `y`. Pemisahan dilakukan dengan membuang kolom target dari
dataframe fitur.

| Dataset | Variabel fitur | Variabel target | Dimensi fitur |
|---|---|---|---|
| CDC Diabetes | `X_bin` | `y_bin` | (253.680, 21) |
| Dry Bean | `X_multi` | `y_multi` | (13.611, 16) |

### 1.2.3. Pengodean Label Target

Pada dataset Dry Bean, kolom target `Class` berisi teks nama jenis kacang. Karena ANN
hanya dapat melakukan operasi aritmetika pada angka, label teks tersebut harus diubah
menjadi representasi numerik. Proses ini dilakukan dalam dua tahap.

**Tahap pertama, *label encoding*.** Setiap nama kelas dipetakan ke bilangan bulat
0 sampai 6 menggunakan `LabelEncoder`. Pemetaan dilakukan secara alfabetis.

| Nilai | Kelas |
|---|---|
| 0 | BARBUNYA |
| 1 | BOMBAY |
| 2 | CALI |
| 3 | DERMASON |
| 4 | HOROZ |
| 5 | SEKER |
| 6 | SIRA |

**Tahap kedua, *one-hot encoding*.** Label bilangan bulat kemudian diubah menjadi
vektor biner berdimensi tujuh menggunakan `to_categorical`. Pendekatan ini diperlukan
karena label bilangan bulat menyiratkan urutan yang sebenarnya tidak ada: angka 6 tidak
berarti "lebih besar" dari angka 3, keduanya hanyalah penanda kelas yang setara.

| Label asli | Setelah label encoding | Setelah one-hot encoding |
|---|---|---|
| BARBUNYA | 0 | [1, 0, 0, 0, 0, 0, 0] |
| BOMBAY | 1 | [0, 1, 0, 0, 0, 0, 0] |
| CALI | 2 | [0, 0, 1, 0, 0, 0, 0] |
| DERMASON | 3 | [0, 0, 0, 1, 0, 0, 0] |
| HOROZ | 4 | [0, 0, 0, 0, 1, 0, 0] |
| SEKER | 5 | [0, 0, 0, 0, 0, 1, 0] |
| SIRA | 6 | [0, 0, 0, 0, 0, 0, 1] |

Dengan representasi ini, keluaran model berupa vektor probabilitas tujuh elemen dapat
dibandingkan langsung dengan label sebenarnya.

Pada dataset CDC Diabetes tidak diperlukan pengodean, karena target `Diabetes_binary`
sudah berupa angka 0 dan 1.

### 1.2.4. Pembagian Data Latih dan Data Uji

Data dibagi menjadi data latih (*training set*) dan data uji (*test set*) dengan
perbandingan 80:20. Pembagian dilakukan menggunakan `train_test_split` dengan dua
parameter penting.

Pertama, `random_state=42` ditetapkan agar pembagian data bersifat deterministik.
Tanpa nilai tetap, pembagian akan berbeda setiap kali kode dijalankan, sehingga hasil
eksperimen tidak dapat direproduksi.

Nilai tetap tersebut belum cukup untuk membuat seluruh eksperimen reproduksibel, karena
proses pelatihan ANN juga melibatkan keacakan pada inisialisasi bobot dan pada
pemilihan neuron yang dimatikan oleh dropout. Karena itu, notebook menetapkan `SEED = 42`
pada awal eksekusi dan meneruskannya ke `random.seed()`, `np.random.seed()`, serta
`tf.random.set_seed()`. Dengan ketiga penetapan tersebut, menjalankan ulang notebook
dari sel pertama akan menghasilkan model dan metrik yang sama persis.

Kedua, `stratify` diisi dengan variabel target agar proporsi setiap kelas tetap sama
pada data latih dan data uji. Tanpa stratifikasi, pembagian acak berisiko membuat kelas
minoritas seperti BOMBAY (3,84%) tidak terwakili secara proporsional pada data uji,
sehingga hasil evaluasi menjadi tidak representatif.

| Dataset | Data latih | Data uji | Total |
|---|---|---|---|
| CDC Diabetes | 202.944 | 50.736 | 253.680 |
| Dry Bean | 10.888 | 2.723 | 13.611 |

Distribusi per kelas setelah pembagian pada dataset Dry Bean:

| Kelas | Data latih | Data uji |
|---|---|---|
| BARBUNYA | 1.057 | 265 |
| BOMBAY | 418 | 104 |
| CALI | 1.304 | 326 |
| DERMASON | 2.837 | 709 |
| HOROZ | 1.542 | 386 |
| SEKER | 1.621 | 406 |
| SIRA | 2.109 | 527 |

Proporsi setiap kelas terjaga pada kedua bagian data, sesuai dengan tujuan stratifikasi.

### 1.2.5. Standardisasi Fitur

Standardisasi dilakukan menggunakan `StandardScaler`, yang mentransformasi setiap fitur
sehingga memiliki rata-rata 0 dan simpangan baku 1. Rumus yang digunakan adalah:

$$z = \frac{x - \mu}{\sigma}$$

dengan $x$ adalah nilai asli, $\mu$ adalah rata-rata fitur, dan $\sigma$ adalah simpangan
baku fitur.

Standardisasi merupakan langkah wajib pada dataset Dry Bean karena rentang nilai antar
fitur sangat jauh berbeda. Fitur `Area` memiliki nilai hingga 251.082, sedangkan
`ShapeFactor2` hanya bernilai sekitar 0,0006. Tanpa standardisasi, fitur dengan rentang
besar akan mendominasi perhitungan gradien, sehingga fitur dengan rentang kecil hampir
tidak berkontribusi terhadap proses pembelajaran.

| Dataset | Sebelum standardisasi | Sesudah standardisasi |
|---|---|---|
| Dry Bean | min 0,000567 \quad max 251.082 | min -14,467 \quad max 6,672 |
| CDC Diabetes | nilai biner dan ordinal | min -5,060 \quad max 10,552 |

Sebagai contoh konkret, rata-rata tiga fitur pada data latih Dry Bean sebelum dan
sesudah standardisasi:

| Fitur | Rata-rata sebelum | Rata-rata sesudah |
|---|---|---|
| Area | 53.018,0726 | 0,0000 |
| ShapeFactor2 | 0,0017 | 0,0000 |
| Compactness | 0,7999 | 0,0000 |

**Pencegahan kebocoran data.** Terdapat satu aturan penting dalam standardisasi:
parameter $\mu$ dan $\sigma$ **hanya boleh dihitung dari data latih**. Pada kode,
hal ini diwujudkan dengan memanggil `fit_transform()` pada data latih, tetapi hanya
`transform()` pada data uji.

Alasan aturan ini bersifat mutlak adalah sebagai berikut. Apabila data uji ikut
digunakan dalam perhitungan $\mu$ dan $\sigma$, model secara tidak langsung telah
mengetahui informasi statistik dari data yang seharusnya belum pernah dilihatnya.
Kondisi ini disebut *data leakage*, dan akibatnya hasil evaluasi menjadi terlalu
optimistis serta tidak mencerminkan performa model pada data baru.

Verifikasi dilakukan dengan memeriksa atribut `n_samples_seen_` pada scaler:

| Scaler | Jumlah sampel yang dipakai | Jumlah data latih | Status |
|---|---|---|---|
| Scaler binary | 202.944 | 202.944 | Sesuai |
| Scaler multi | 10.888 | 10.888 | Sesuai |

Kedua scaler terbukti hanya di-*fit* menggunakan data latih, sehingga tidak terjadi
kebocoran data.

### 1.2.6. Perhitungan Bobot Kelas

Langkah tambahan ini hanya diterapkan pada dataset CDC Diabetes. Karena rasio kelas
mencapai 86,07 : 13,93, model berisiko mengabaikan kelas minoritas dan hanya belajar
menebak kelas mayoritas.

Bobot kelas dihitung menggunakan `compute_class_weight` dengan parameter
`class_weight="balanced"`. Fungsi ini memberikan bobot berbanding terbalik dengan
frekuensi kelas: kelas yang jarang muncul mendapat bobot lebih besar.

| Kelas | Jumlah di data latih | Bobot |
|---|---|---|
| 0 (Tidak diabetes) | 174.667 | 0,5809 |
| 1 (Diabetes) | 28.277 | 3,5885 |

Bobot kelas 1 sekitar **6,18 kali** lebih besar daripada kelas 0. Secara konseptual,
bobot ini memberi tahu model bahwa kesalahan dalam mengklasifikasikan satu penderita
diabetes sebagai orang sehat harus "dihukum" sekitar enam kali lebih berat dibandingkan
kesalahan sebaliknya. Konsekuensi dari strategi ini dibahas pada Bab 3.

\newpage

# Bab 2. Landasan Teori

## 2.1. Penjelasan Metode dan Model Learning

### 2.1.1. Artificial Neural Network

*Artificial Neural Network* (ANN) adalah model pembelajaran mesin yang terinspirasi
oleh cara kerja jaringan neuron biologis. ANN tersusun dari sejumlah unit komputasi
yang disebut **neuron** atau **node**, yang diorganisasikan dalam beberapa **layer**
dan dihubungkan oleh **bobot** (*weight*) yang dapat disesuaikan.

Setiap neuron menerima sejumlah masukan $x_1, x_2, \ldots, x_n$, mengalikannya dengan
bobot $w_1, w_2, \ldots, w_n$, menjumlahkannya, menambahkan sebuah nilai bias $b$, lalu
meneruskan hasilnya melalui sebuah **fungsi aktivasi** $f$:

$$y = f\left(\sum_{i=1}^{n} w_i x_i + b\right)$$

Proses pembelajaran ANN adalah proses mencari nilai bobot dan bias yang membuat
keluaran model sedekat mungkin dengan nilai yang sebenarnya. Pencarian ini dilakukan
secara iteratif menggunakan algoritma *gradient descent* dan *backpropagation*.

### 2.1.2. Arsitektur Multilayer Perceptron

Arsitektur yang digunakan pada eksperimen ini adalah *Multilayer Perceptron* (MLP),
yaitu ANN yang tersusun dari tiga jenis layer:

**Layer masukan (*input layer*)** menerima vektor fitur dari data. Jumlah neuron pada
layer ini sama dengan jumlah fitur dataset, dan layer ini tidak melakukan komputasi
selain meneruskan nilai masukan.

**Layer tersembunyi (*hidden layer*)** melakukan transformasi non-linear terhadap
representasi data. Setiap layer tersembunyi terdiri dari sejumlah neuron yang masing-masing
terhubung penuh (*fully connected*) ke seluruh neuron pada layer sebelumnya. Jumlah
layer dan jumlah neuron per layer merupakan **hyperparameter** yang ditentukan oleh
perancang model.

**Layer keluaran (*output layer*)** menghasilkan prediksi akhir. Jumlah neuron pada
layer ini bergantung pada jenis permasalahan klasifikasi yang dihadapi.

### 2.1.3. Fungsi Aktivasi

Fungsi aktivasi berperan memasukkan sifat non-linear ke dalam jaringan. Tanpa fungsi
aktivasi, susunan beberapa layer akan ekuivalen dengan satu transformasi linear saja,
sehingga kedalaman jaringan menjadi tidak bermakna.

**ReLU (*Rectified Linear Unit*)** digunakan pada layer tersembunyi. Fungsi ini
didefinisikan sebagai:

$$f(x) = \max(0, x)$$

ReLU dipilih karena komputasinya sederhana dan tidak mengalami masalah *vanishing
gradient* sebagaimana yang sering terjadi pada fungsi sigmoid ketika jaringan memiliki
banyak layer.

**Sigmoid** digunakan pada layer keluaran untuk kasus binary-class. Fungsi ini
memetakan nilai apa pun ke rentang antara 0 dan 1:

$$\sigma(x) = \frac{1}{1 + e^{-x}}$$

Keluaran sigmoid dapat ditafsirkan sebagai probabilitas keanggotaan pada kelas positif.
Dengan satu neuron keluaran, nilai 0,84 berarti model memperkirakan probabilitas 84%
bahwa data tersebut termasuk kelas 1.

**Softmax** digunakan pada layer keluaran untuk kasus multi-class. Fungsi ini
mentransformasi vektor $z$ berdimensi $K$ menjadi vektor probabilitas yang totalnya
sama dengan 1:

$$\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}$$

Softmax diperlukan karena pada kasus multi-class, kelas-kelas bersifat saling
meniadakan (*mutually exclusive*). Jika sigmoid digunakan pada tujuh neuron keluaran,
masing-masing neuron akan menghasilkan nilai 0--1 secara independen, sehingga totalnya
bisa melebihi 1 dan tidak lagi bermakna sebagai probabilitas.

### 2.1.4. Fungsi Kerugian

Fungsi kerugian (*loss function*) mengukur seberapa jauh prediksi model dari nilai
sebenarnya. Nilai kerugian inilah yang diminimalkan selama proses pelatihan.

**Binary cross-entropy** digunakan untuk kasus binary-class:

$$L = -\frac{1}{N}\sum_{i=1}^{N}\left[y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)\right]$$

**Categorical cross-entropy** digunakan untuk kasus multi-class:

$$L = -\frac{1}{N}\sum_{i=1}^{N}\sum_{k=1}^{K} y_{ik} \log(\hat{y}_{ik})$$

Kedua fungsi kerugian ini merupakan pasangan yang sesuai dengan fungsi aktivasi
keluarannya. Penggunaan sigmoid dengan categorical cross-entropy, atau softmax dengan
binary cross-entropy, akan menghasilkan proses pembelajaran yang tidak stabil.

### 2.1.5. Optimizer Adam

*Adaptive Moment Estimation* (Adam) adalah algoritma optimasi yang menyesuaikan laju
pembelajaran (*learning rate*) secara individual untuk setiap parameter. Adam menyimpan
rata-rata bergerak dari gradien (momen pertama) dan rata-rata bergerak dari kuadrat
gradien (momen kedua), lalu menggunakan keduanya untuk menentukan besar langkah
pembaruan setiap bobot.

Adam dipilih karena konvergensinya relatif cepat dan tidak terlalu sensitif terhadap
pemilihan laju pembelajaran awal. Pada eksperimen ini digunakan laju pembelajaran 0,001.

### 2.1.6. Dropout

*Dropout* adalah teknik regularisasi yang secara acak "mematikan" sebagian neuron
selama proses pelatihan. Pada setiap langkah pelatihan, setiap neuron memiliki
probabilitas $p$ untuk diabaikan sementara.

Teknik ini mencegah model menjadi terlalu bergantung pada neuron tertentu, sehingga
model dipaksa mempelajari representasi yang lebih tersebar dan tahan terhadap
*overfitting*. Pada eksperimen ini digunakan $p = 0,2$, artinya 20% neuron dimatikan
secara acak pada setiap langkah pelatihan.

Perlu dicatat bahwa dropout hanya aktif selama pelatihan. Pada saat pengujian, seluruh
neuron diaktifkan kembali. Hal ini menjelaskan mengapa akurasi pada data validasi dapat
lebih tinggi daripada akurasi pada data latih, sebagaimana akan terlihat pada Bab 3.

### 2.1.7. Early Stopping

*Early stopping* adalah teknik untuk menghentikan pelatihan sebelum jumlah epoch yang
direncanakan tercapai, apabila performa pada data validasi tidak lagi menunjukkan
perbaikan.

Mekanisme kerjanya adalah sebagai berikut. Nilai kerugian validasi dipantau pada setiap
epoch. Apabila nilai tersebut tidak menurun selama sejumlah epoch berturut-turut
(parameter `patience`), pelatihan dihentikan. Dengan `restore_best_weights=True`, bobot
model dikembalikan ke kondisi terbaik yang pernah dicapai, bukan kondisi pada epoch
terakhir.

Teknik ini mencegah *overfitting* yang terjadi ketika model mulai menghafal data latih
alih-alih mempelajari pola umum.

### 2.1.8. Bobot Kelas

*Class weight* adalah teknik penanganan data tidak seimbang yang diterapkan pada fungsi
kerugian. Setiap kesalahan klasifikasi dikalikan dengan bobot kelas dari data yang
salah diklasifikasikan tersebut.

Dengan pemberian bobot berbanding terbalik terhadap frekuensi kelas, kesalahan pada
kelas minoritas menjadi "lebih mahal" secara matematis. Akibatnya, model terdorong
untuk lebih memperhatikan kelas minoritas, meskipun harus mengorbankan sebagian
akurasi keseluruhan.

### 2.1.9. Metrik Evaluasi

**Accuracy** mengukur proporsi prediksi yang benar terhadap total prediksi:

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

**Precision** mengukur proporsi data yang benar-benar positif di antara semua data yang
diprediksi positif:

$$\text{Precision} = \frac{TP}{TP + FP}$$

**Recall** (atau *sensitivity*) mengukur proporsi data positif yang berhasil ditemukan
di antara semua data yang sebenarnya positif:

$$\text{Recall} = \frac{TP}{TP + FN}$$

**F1-score** adalah rata-rata harmonik dari precision dan recall:

$$F1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

Rata-rata harmonik digunakan, bukan rata-rata aritmetika, karena rata-rata harmonik
memberi penalti lebih besar apabila salah satu nilai sangat rendah. Dengan demikian,
F1-score tinggi hanya dapat dicapai apabila precision dan recall keduanya tinggi.

**ROC-AUC** (*Area Under the Receiver Operating Characteristic Curve*) mengukur
kemampuan model membedakan kelas positif dan negatif pada berbagai nilai threshold.
Nilai 1,0 menyatakan pemisahan sempurna, sedangkan 0,5 menyatakan performa setara
tebakan acak. Berbeda dengan metrik lain, ROC-AUC tidak bergantung pada pemilihan
threshold tertentu, sehingga cocok digunakan pada data yang tidak seimbang.

**PR-AUC** (*area under the precision-recall curve*) atau *average precision* mengukur
kualitas model dengan cara menjumlahkan precision pada setiap kenaikan recall:

$$\text{AP} = \sum_{n} \left( R_n - R_{n-1} \right) P_n$$

Pada data yang sangat tidak seimbang, ROC-AUC cenderung memberi kesan performa lebih
baik daripada kenyataannya, karena sumbu *false positive rate* dibagi dengan jumlah
negatif yang sangat besar. PR-AUC tidak memiliki kelemahan tersebut: kurvanya dibangun
langsung dari precision dan recall kelas positif. Garis dasar PR-AUC bukan 0,5 melainkan
proporsi kelas positif pada data (*prevalence*), sehingga model yang berguna harus
berada jauh di atas nilai tersebut.

**Lift** menyatakan berapa kali lipat precision model dibandingkan pemilihan acak:

$$\text{Lift} = \frac{\text{Precision}}{\text{Prevalence}}$$

Lift bernilai 1,0 apabila model tidak lebih baik daripada menebak sebanding proporsi
kelas. Nilai lift lebih mudah ditafsirkan secara praktis daripada precision, karena
sudah memperhitungkan seberapa langka kelas positif pada data.

**Brier score** mengukur ketepatan nilai probabilitas, bukan hanya urutannya:

$$\text{Brier} = \frac{1}{N} \sum_{i=1}^{N} \left( p_i - y_i \right)^2$$

Nilai 0 menyatakan probabilitas yang sempurna. **Expected Calibration Error (ECE)**
membandingkan rata-rata keyakinan model dengan proporsi positif nyata pada setiap
selang probabilitas:

$$\text{ECE} = \sum_{b=1}^{B} \frac{n_b}{N} \left| \text{acc}(b) - \text{conf}(b) \right|$$

Model yang terkalibrasi baik memiliki ECE mendekati 0. Apabila rata-rata probabilitas
keluaran jauh lebih tinggi daripada proporsi positif sebenarnya, model disebut
*overconfident*: probabilitasnya dapat dipakai untuk mengurutkan data, tetapi tidak dapat
ditafsirkan sebagai risiko sesungguhnya. Kalibrasi dapat diperbaiki dengan *Platt
scaling*, yaitu regresi logistik satu dimensi yang dilatih pada data validasi untuk
memetakan probabilitas mentah menjadi probabilitas terkalibrasi.

**Interval kepercayaan bootstrap** dipakai untuk mengukur ketidakpastian setiap metrik.
Data uji diambil ulang secara acak *with replacement* sebanyak 1.000 kali, metrik dihitung
pada setiap resampel, lalu diambil persentil ke-2,5 dan ke-97,5 sebagai batas bawah dan
batas atas interval kepercayaan 95%. Metode ini tidak mengasumsikan bentuk distribusi
tertentu dan hanya memerlukan satu model yang sudah terlatih.

Pada kasus multi-class, digunakan rata-rata **macro**, yaitu rata-rata skor setiap
kelas tanpa mempertimbangkan jumlah sampel per kelas. Pendekatan ini lebih jujur
dibandingkan rata-rata *weighted* pada data tidak seimbang, karena kelas kecil seperti
BOMBAY memperoleh bobot yang sama dengan kelas besar seperti DERMASON.

## 2.2. Skema Eksperimen dalam ANN Learning

### 2.2.1. Konfigurasi Umum

Kedua model dibangun menggunakan satu fungsi yang sama, yaitu `build_ann()`, agar
struktur keduanya konsisten dan perbedaan hanya terletak pada konfigurasi keluaran.
Fungsi ini menerima parameter dimensi masukan, dimensi keluaran, susunan neuron pada
layer tersembunyi, tingkat dropout, dan fungsi aktivasi keluaran.

| Komponen | Konfigurasi umum |
|---|---|
| Arsitektur | Multilayer Perceptron (fully connected) |
| Layer tersembunyi | 2 layer: 64 neuron dan 32 neuron |
| Aktivasi layer tersembunyi | ReLU |
| Regularisasi | Dropout 0,2 pada setiap layer tersembunyi |
| Optimizer | Adam, learning rate 0,001 |
| Validation split | 15% dari data latih |
| Batch size (multi) | 64 |
| Batch size (binary) | 256 |
| Early stopping patience | 8 (multi), 5 (binary) |

### 2.2.2. Konfigurasi Model Multi-class

| Komponen | Nilai |
|---|---|
| Dataset | Dry Bean |
| Dimensi masukan | 16 |
| Susunan layer | 16 $\rightarrow$ 64 $\rightarrow$ 32 $\rightarrow$ 7 |
| Aktivasi keluaran | Softmax |
| Fungsi kerugian | Categorical cross-entropy |
| Maksimum epoch | 60 |
| Jumlah parameter | 3.399 |
| Class weight | Tidak digunakan |

Perhitungan jumlah parameter:

- Layer 1: $(16 \times 64) + 64 = 1.088$ parameter
- Layer 2: $(64 \times 32) + 32 = 2.080$ parameter
- Layer 3: $(32 \times 7) + 7 = 231$ parameter
- Total: $1.088 + 2.080 + 231 = 3.399$ parameter

### 2.2.3. Konfigurasi Model Binary

| Komponen | Nilai |
|---|---|
| Dataset | CDC Diabetes |
| Dimensi masukan | 21 |
| Susunan layer | 21 $\rightarrow$ 64 $\rightarrow$ 32 $\rightarrow$ 1 |
| Aktivasi keluaran | Sigmoid |
| Fungsi kerugian | Binary cross-entropy |
| Maksimum epoch | 40 |
| Jumlah parameter | 3.521 |
| Class weight | Ya (0,5809 dan 3,5885) |

Perhitungan jumlah parameter:

- Layer 1: $(21 \times 64) + 64 = 1.408$ parameter
- Layer 2: $(64 \times 32) + 32 = 2.080$ parameter
- Layer 3: $(32 \times 1) + 1 = 33$ parameter
- Total: $1.408 + 2.080 + 33 = 3.521$ parameter

### 2.2.4. Ringkasan Perbedaan Konfigurasi

| Aspek | Multi-class (Dry Bean) | Binary (CDC Diabetes) |
|---|---|---|
| Neuron keluaran | 7 | 1 |
| Aktivasi keluaran | Softmax | Sigmoid |
| Fungsi kerugian | Categorical cross-entropy | Binary cross-entropy |
| Bentuk target | One-hot (7 kolom) | Skalar (0 atau 1) |
| Pengambilan keputusan | `argmax` dari 7 probabilitas | Threshold 0,5 (dievaluasi), 0,60 (dipakai) |
| Class weight | Tidak | Ya |
| Batch size | 64 | 256 |

Perbedaan batch size ditetapkan karena ukuran dataset berbeda jauh. Dataset CDC
Diabetes memiliki 202.944 baris data latih, sekitar 19 kali lebih besar daripada data
latih Dry Bean. Penggunaan batch size 256 mempercepat pelatihan tanpa mengorbankan
kualitas konvergensi.

### 2.2.5. Alur Eksperimen

Alur eksperimen yang dijalankan pada notebook adalah sebagai berikut:

1. Memuat dataset dan memeriksa dimensi serta tipe data
2. Memisahkan fitur dan target, lalu memeriksa kualitas data
3. Melakukan pengodean label (khusus multi-class)
4. Membagi data menjadi data latih dan data uji dengan stratifikasi
5. Melakukan standardisasi fitur
6. Menghitung bobot kelas (khusus binary)
7. Membangun arsitektur model ANN
8. Melakukan kompilasi dan pelatihan model
9. Memvisualisasikan riwayat pelatihan (*loss* dan *accuracy* per epoch)
10. Melakukan prediksi pada data uji
11. Menghitung metrik evaluasi dan confusion matrix
12. Menyimpan model, scaler, dan hasil metrik

### 2.2.6. Skenario Eksperimen Tambahan

Selain model utama, dijalankan tiga skenario tambahan untuk memperoleh pemahaman yang
lebih mendalam:

**Skenario A — Perbandingan dengan dan tanpa bobot kelas.** Model binary dilatih ulang
tanpa `class_weight` untuk mengukur pengaruh strategi penanganan data tidak seimbang.

**Skenario B — Perbandingan arsitektur.** Model multi-class dilatih dengan tiga susunan
layer berbeda (64-32, 128-64, dan 128-64-32) untuk mengamati pengaruh kedalaman dan
lebar jaringan.

**Skenario C — Optimasi threshold.** Nilai threshold keputusan model binary divariasikan
dari 0,30 hingga 0,80 untuk mengamati pergeseran trade-off antara precision dan recall.

Pada Skenario C, penentuan threshold terbaik dilakukan menggunakan **data validasi**,
bukan data uji. Data validasi diambil dari 15% bagian akhir data latih. Hal ini penting
agar hasil evaluasi akhir pada data uji tetap jujur: apabila threshold dipilih
berdasarkan data uji, maka data uji telah ikut berperan dalam proses pengambilan
keputusan, sehingga hasil evaluasinya tidak lagi mencerminkan performa pada data yang
benar-benar belum pernah dilihat.

Empat skenario berikutnya dijalankan sebagai pemeriksaan tambahan atas hasil utama.
Skenario D sampai G memakai model dan scaler yang sudah tersimpan, kecuali Skenario F
yang memang memerlukan pelatihan ulang.

**Skenario D — Analisis PR-AUC dan lift.** Model binary yang sama dievaluasi dengan
PR-AUC dan lift, dua metrik yang lebih sesuai untuk kelas timpang daripada ROC-AUC.
Tidak ada pelatihan ulang.

**Skenario E — Perbandingan dengan model pembanding.** Regresi logistik, pohon keputusan
(`max_depth=10`), dan *gradient boosting* (`HistGradientBoostingClassifier`, 200 iterasi)
dilatih pada pembagian data, scaler, dan bobot kelas yang sama persis dengan model ANN.
Tujuannya menguji apakah arsitektur ANN benar-benar memberi keunggulan dibandingkan model
yang lebih sederhana. Ketiga pembanding dipilih karena tidak memerlukan pustaka tambahan
di luar `scikit-learn` dan mewakili tiga keluarga model berbeda: linear, pohon tunggal,
dan ansambel pohon.

**Skenario F — Pemeriksaan kebocoran duplikat.** Seluruh baris duplikat identik dibuang
dari dataset binary sebelum pembagian data, lalu model dilatih ulang dengan konfigurasi
yang sama. Perbandingan hasil sebelum dan sesudah pembersihan menguji apakah skor tinggi
hanya muncul karena data uji memuat baris yang sama dengan data latih.

**Skenario G — Kalibrasi probabilitas.** Probabilitas keluaran model binary diperiksa
dengan Brier score dan ECE, kemudian dikalibrasi dengan *Platt scaling* yang dilatih pada
data validasi. Tujuannya menilai apakah nilai probabilitas dapat ditafsirkan sebagai
risiko, bukan hanya sebagai peringkat.

\newpage

# Bab 3. Hasil Eksperimen dan Pembahasan

## 3.1. Hasil Pelatihan Model ANN

### 3.1.1. Pelatihan Model Multi-class (Dry Bean)

Model multi-class dilatih dengan maksimum 60 epoch dan early stopping dengan
`patience=8`. Berbeda dari model binary, pelatihan model ini **tidak pernah memicu
early stopping**: tidak pernah ada delapan epoch berturut-turut tanpa perbaikan loss
validasi, sehingga seluruh 60 epoch terpakai. Loss validasi terendah dicapai pada
epoch ke-58 (0,1841), dan bobot model dikembalikan ke kondisi epoch tersebut.

Ringkasan perkembangan pelatihan pada beberapa epoch kunci:

| Epoch | Acc. latih | Acc. validasi | Loss latih | Loss validasi |
|---|---|---|---|---|
| 1 | 0,6561 | 0,8439 | 0,9690 | 0,4686 |
| 2 | 0,8480 | 0,9100 | 0,4546 | 0,2960 |
| 3 | 0,8834 | 0,9241 | 0,3446 | 0,2549 |
| 5 | 0,9048 | 0,9272 | 0,2778 | 0,2277 |
| 10 | 0,9167 | 0,9308 | 0,2438 | 0,2093 |
| 20 | 0,9253 | 0,9315 | 0,2188 | 0,1944 |
| 30 | 0,9241 | 0,9339 | 0,2145 | 0,1887 |
| 40 | 0,9292 | 0,9339 | 0,2061 | 0,1858 |
| 50 | 0,9276 | 0,9321 | 0,2057 | 0,1875 |
| **58** | **0,9290** | **0,9339** | **0,1989** | **0,1841** |
| 60 | 0,9301 | 0,9351 | 0,1951 | 0,1841 |

Dari tabel tersebut dapat diamati tiga hal penting.

**Pertama, konvergensi terjadi sangat cepat.** Pada epoch pertama, akurasi latih baru
mencapai 0,6561, tetapi pada epoch kelima sudah melonjak ke 0,9048. Sebagian besar
pembelajaran terjadi dalam lima epoch pertama.

**Kedua, terjadi *diminishing returns* yang sangat jelas.** Kenaikan akurasi validasi
pada setiap rentang epoch adalah sebagai berikut:

| Rentang epoch | Kenaikan akurasi validasi |
|---|---|
| 1 $\rightarrow$ 5 | +8,32 poin persen |
| 5 $\rightarrow$ 10 | +0,36 poin persen |
| 10 $\rightarrow$ 30 | +0,31 poin persen |
| 30 $\rightarrow$ 58 | +0,00 poin persen |

Setelah epoch ke-10, akurasi validasi bergerak mendatar di kisaran 0,93. Kenaikan
20 epoch berikutnya (epoch 10 ke epoch 30) hanya sebesar 0,31 poin persen, dan dari
epoch 30 hingga epoch 58 nilainya praktis tidak berubah. Ini menunjukkan bahwa model
telah mencapai batas kemampuannya dalam menangkap pola dari data yang tersedia.

**Ketiga, akurasi validasi lebih tinggi daripada akurasi latih.** Sebagai contoh pada
epoch 58, akurasi latih 0,9290 sedangkan akurasi validasi 0,9339. Kondisi ini bukan
merupakan kesalahan, melainkan konsekuensi langsung dari penggunaan dropout. Selama
pelatihan, 20% neuron dimatikan secara acak sehingga model bekerja dalam kondisi yang
lebih sulit. Pada saat validasi, seluruh neuron diaktifkan sehingga performa model
meningkat.

![Riwayat pelatihan model multi-class](../output/figures/history_multi.png)

Grafik di atas menunjukkan bahwa kurva loss latih dan loss validasi bergerak berdekatan
sejak epoch ke-10, dengan celah yang tidak melebar hingga epoch terakhir. Pola ini
menandakan bahwa model tidak mengalami overfitting berat. Perhatikan bahwa loss latih
justru masih berada di atas loss validasi pada sebagian besar epoch, yang kembali
merupakan efek dropout. Karena tidak ada tanda kenaikan loss validasi yang konsisten,
early stopping tidak pernah aktif dan pelatihan berhenti karena batas epoch tercapai,
bukan karena dihentikan lebih awal.

### 3.1.2. Pelatihan Model Binary (CDC Diabetes)

Model binary dilatih dengan maksimum 40 epoch dan early stopping dengan `patience=5`.
Pelatihan terhenti pada epoch ke-23, dan bobot dikembalikan ke kondisi terbaik yang
dicapai pada epoch ke-18.

| Epoch | Acc. latih | Acc. validasi | Loss latih | Loss validasi |
|---|---|---|---|---|
| 1 | 0,6954 | 0,6933 | 0,5345 | 0,5275 |
| 2 | 0,7042 | 0,7025 | 0,5143 | 0,5232 |
| 3 | 0,7081 | 0,7049 | 0,5110 | 0,5160 |
| 5 | 0,7102 | 0,7093 | 0,5081 | 0,5129 |
| 10 | 0,7104 | 0,7093 | 0,5058 | 0,5126 |
| 13 | 0,7119 | 0,7116 | 0,5047 | 0,5082 |
| **18** | **0,7114** | **0,7130** | **0,5023** | **0,5081** |
| 20 | 0,7133 | 0,7099 | 0,5024 | 0,5114 |
| 22 | 0,7130 | 0,7071 | 0,5025 | 0,5140 |
| 23 | 0,7121 | 0,7096 | 0,5027 | 0,5160 |

Perilaku pelatihan model ini berbeda dari model multi-class. Loss validasi mencapai
titik terendah pada epoch ke-18 (0,5081), lalu **naik** kembali hingga 0,5160 pada epoch
ke-23, sementara loss latih relatif mendatar di kisaran 0,502--0,503. Pola ini
merupakan tanda awal *overfitting*: model mulai menghafal data latih dan kehilangan
kemampuan generalisasi.

Early stopping bekerja tepat pada kondisi ini. Pelatihan dihentikan pada epoch ke-23,
dan bobot dikembalikan ke kondisi epoch ke-18 yang memiliki loss validasi terendah.
Dengan demikian, model yang dievaluasi pada Bab 3.2 adalah model pada epoch ke-18,
bukan model pada epoch ke-23 yang performanya lebih buruk.

Perlu diperhatikan bahwa akurasi yang dicapai model ini hanya sekitar 0,71, jauh di
bawah angka 0,86 yang dapat dicapai oleh model yang selalu menebak kelas mayoritas.
Rendahnya akurasi ini bukan merupakan kegagalan, melainkan **konsekuensi yang disengaja**
dari penerapan bobot kelas. Penjelasan lengkapnya disajikan pada Bab 3.1.3.

![Riwayat pelatihan model binary](../output/figures/history_bin.png)

Grafik model binary menunjukkan kurva yang jauh lebih berfluktuasi dibandingkan model
multi-class, terutama pada kurva validasi. Fluktuasi ini wajar terjadi karena dua hal:
pertama, bobot kelas membuat distribusi kesalahan tidak seimbang; kedua, data validasi
diambil dari 15% data latih yang masih sangat tidak seimbang, sehingga satu perubahan
kecil pada prediksi kelas minoritas berdampak besar terhadap nilai loss.

### 3.1.3. Pengaruh Bobot Kelas terhadap Pelatihan

Untuk mengukur dampak nyata dari strategi bobot kelas, model binary dilatih ulang
dengan konfigurasi identik tetapi tanpa `class_weight`. Kedua model kemudian diuji pada
data uji yang sama.

| Metrik | Tanpa class weight | Dengan class weight | Perubahan |
|---|---|---|---|
| Accuracy | 0,8640 | 0,7087 | -0,1553 |
| Recall | 0,1382 | **0,8137** | **+0,6755** |
| F1-score | 0,2207 | 0,4377 | +0,2170 |

Hasil ini merupakan temuan paling penting pada eksperimen binary. Penjelasannya
adalah sebagai berikut.

Model **tanpa** bobot kelas memperoleh akurasi tinggi (86,40%) karena model tersebut
menemukan strategi termudah: menebak hampir semua data sebagai kelas mayoritas ("tidak
diabetes"). Akurasi tinggi ini menyesatkan, karena recall-nya hanya **0,1382**. Artinya,
dari 100 penderita diabetes, hanya **13 orang** yang berhasil terdeteksi, sementara
**87 orang lainnya lolos** tanpa teridentifikasi.

Model **dengan** bobot kelas menghasilkan akurasi lebih rendah (70,87%), tetapi
recall-nya melonjak menjadi **0,8137**. Artinya, dari 100 penderita diabetes, **81 orang**
berhasil terdeteksi.

Apabila hanya melihat angka akurasi, model tanpa bobot kelas tampak lebih baik. Namun
untuk konteks skrining kesehatan, kesimpulan tersebut keliru. Keberhasilan sebuah model
skrining tidak diukur dari seberapa sering model menjawab benar secara keseluruhan,
melainkan dari seberapa kecil kemungkinan penderita penyakit lolos tanpa terdeteksi.

![Perbandingan efek class weight](../output/figures/perbandingan_class_weight.png)

### 3.1.4. Pengaruh Arsitektur terhadap Performa

Untuk menguji apakah performa model multi-class dapat ditingkatkan melalui perubahan
arsitektur, dilakukan pelatihan dengan tiga susunan layer berbeda. Seluruh konfigurasi
lain dipertahankan identik.

| Arsitektur | Accuracy | Selisih terhadap baseline |
|---|---|---|
| 64-32 (baseline) | 0,9214 | — |
| **128-64** | **0,9254** | **+0,40 poin persen** |
| 128-64-32 | 0,9240 | +0,26 poin persen |

Hasil ini menunjukkan dua hal.

**Pertama, penambahan lebar jaringan memberi perbaikan yang sangat kecil.** Memperbesar
layer dari 64-32 menjadi 128-64 hanya menaikkan akurasi sebesar 0,40 poin persen.
Kenaikan sekecil ini berada dalam rentang variasi acak yang dapat muncul hanya karena
perbedaan inisialisasi bobot awal.

**Kedua, penambahan kedalaman jaringan tidak memberi perbaikan yang berarti.**
Arsitektur tiga layer tersembunyi (128-64-32) menghasilkan akurasi 0,9240, hanya
0,26 poin persen lebih tinggi daripada baseline dua layer. Dengan hanya 10.888 data
latih dan 16 fitur, jaringan yang lebih dalam tidak memiliki cukup data untuk
memanfaatkan kapasitas tambahannya secara berarti.

Kesimpulan dari eksperimen ini adalah bahwa **performa model dibatasi oleh kualitas
informasi pada data, bukan oleh kapasitas model**. Menambah neuron atau layer tidak
dapat menciptakan informasi yang tidak ada pada fitur. Batas performa yang wajar untuk
dataset Dry Bean berada pada kisaran 0,92--0,93, dan model baseline sudah berada di
dalam kisaran tersebut.

## 3.2. Hasil Pengujian Model ANN

### 3.2.1. Hasil Pengujian Model Multi-class (Dry Bean)

Model multi-class diuji pada 2.723 data uji yang belum pernah dilihat selama pelatihan.
Prediksi ditentukan dengan mengambil indeks probabilitas tertinggi (*argmax*) dari
tujuh nilai keluaran softmax.

**Metrik evaluasi keseluruhan:**

| Metrik | Nilai |
|---|---|
| Accuracy | 0,9240 |
| Precision (macro) | 0,9380 |
| Recall (macro) | 0,9339 |
| F1-score (macro) | 0,9357 |
| ROC-AUC (OvR, macro) | 0,9956 |
| PR-AUC (macro) | 0,9815 |

Model mencapai akurasi **92,40%**, yang berarti dari 2.723 data uji, sebanyak 2.516 data
berhasil diklasifikasikan dengan benar.

Dengan *bootstrap* 1.000 resampel, interval kepercayaan 95% untuk accuracy adalah
**[0,9137; 0,9335]** dan untuk F1-score macro **[0,9265; 0,9440]**. Lebar interval sekitar
dua poin persen tersebut berasal dari ukuran data uji yang hanya 2.723 baris. Seluruh
angka pada tabel di atas berada di dalam rentang tersebut, sehingga nilai titik tunggal
tidak boleh ditafsirkan lebih presisi daripada rentangnya.

**Metrik per kelas:**

| Kelas | Precision | Recall | F1-score | Jumlah data uji |
|---|---|---|---|---|
| BARBUNYA | 0,94 | 0,91 | 0,92 | 265 |
| BOMBAY | 1,00 | 1,00 | 1,00 | 104 |
| CALI | 0,94 | 0,94 | 0,94 | 326 |
| DERMASON | 0,90 | 0,94 | 0,92 | 709 |
| HOROZ | 0,96 | 0,96 | 0,96 | 386 |
| SEKER | 0,95 | 0,96 | 0,95 | 406 |
| SIRA | 0,89 | 0,83 | 0,86 | 527 |

**Confusion matrix** (baris menyatakan kelas aktual, kolom menyatakan kelas prediksi;
BAR = BARBUNYA, BOM = BOMBAY, CAL = CALI, DER = DERMASON, HOR = HOROZ, SEK = SEKER,
SIR = SIRA):

| Aktual | BAR | BOM | CAL | DER | HOR | SEK | SIR |
|:-------------------|----:|----:|----:|----:|----:|----:|----:|
| BARBUNYA | **240** | 0 | 16 | 0 | 0 | 3 | 6 |
| BOMBAY | 0 | **104** | 0 | 0 | 0 | 0 | 0 |
| CALI | 10 | 0 | **307** | 0 | 5 | 2 | 2 |
| DERMASON | 0 | 0 | 0 | **667** | 0 | 10 | 32 |
| HOROZ | 1 | 0 | 4 | 6 | **370** | 0 | 5 |
| SEKER | 2 | 0 | 0 | 5 | 0 | **388** | 11 |
| SIRA | 3 | 0 | 1 | 67 | 9 | 7 | **440** |

![Confusion matrix model multi-class](../output/figures/cm_multi.png)

Dari confusion matrix tersebut dapat ditarik beberapa temuan.

**BOMBAY terklasifikasi sempurna.** Seluruh 104 data BOMBAY berhasil dikenali tanpa
satu pun kesalahan. Hal ini wajar karena BOMBAY adalah varietas dengan ukuran paling
kecil dan bentuk paling khas, sehingga sangat berbeda secara geometris dari enam kelas
lainnya.

**SIRA merupakan kelas tersulit.** Dari 527 data SIRA, sebanyak 67 data (12,7%) salah
diklasifikasikan sebagai DERMASON, dan 9 data sebagai HOROZ. Recall SIRA adalah yang
terendah (0,83). Penyebabnya dapat dilihat pada confusion matrix: kesalahan SIRA hampir
seluruhnya mengarah ke DERMASON, yang menunjukkan bahwa kedua kelas ini memiliki
karakteristik geometris yang saling tumpang tindih.

**DERMASON juga banyak tertukar dengan SIRA.** Sebanyak 32 dari 709 data DERMASON
(4,5%) diprediksi sebagai SIRA. Hubungan dua arah ini menegaskan bahwa batas antara
SIRA dan DERMASON tidak dapat dipisahkan secara sempurna oleh 16 fitur geometris yang
tersedia.

**BARBUNYA memiliki precision tinggi tetapi recall lebih rendah.** Precision 0,94
menunjukkan bahwa ketika model memprediksi BARBUNYA, hampir selalu benar. Namun recall
0,91 menunjukkan masih ada data BARBUNYA yang terlewat, sebagian besar (16 data) salah
diprediksi sebagai CALI.

**F1-score macro lebih tinggi daripada accuracy.** Nilai F1 macro (0,9357) sedikit
lebih tinggi daripada accuracy (0,9240). Ini merupakan indikasi yang baik: model tidak
mengabaikan kelas-kelas kecil. Apabila model hanya pandai pada kelas besar, F1 macro
akan jauh lebih rendah daripada accuracy.

### 3.2.2. Hasil Pengujian Model Binary (CDC Diabetes)

Model binary diuji pada 50.736 data uji. Prediksi ditentukan dengan membandingkan
probabilitas keluaran sigmoid terhadap threshold 0,5, yaitu nilai *default*. Pengaruh
pemilihan threshold lain dibahas pada Bab 3.2.3.

**Metrik evaluasi keseluruhan:**

| Metrik | Nilai |
|---|---|
| Accuracy | 0,7087 |
| Precision | 0,2993 |
| Recall | 0,8137 |
| F1-score | 0,4377 |
| ROC-AUC | 0,8261 |
| PR-AUC | 0,4181 |

Interval kepercayaan 95% pada data uji 50.736 baris: accuracy **[0,7047; 0,7127]**,
precision **[0,2927; 0,3057]**, recall **[0,8039; 0,8229]**, F1-score **[0,4297; 0,4451]**,
dan PR-AUC **[0,4083; 0,4284]**. Rentangnya lebih sempit daripada dataset Dry Bean karena
jumlah data uji jauh lebih besar. Pembahasan PR-AUC dan lift sebagai metrik utama untuk
kelas timpang ada pada Bab 3.2.5.

**Metrik per kelas:**

| Kelas | Precision | Recall | F1-score | Jumlah data uji |
|---|---|---|---|---|
| Tidak Diabetes | 0,96 | 0,69 | 0,80 | 43.667 |
| Diabetes | 0,30 | 0,81 | 0,44 | 7.069 |

**Confusion matrix:**

| Aktual $\backslash$ Prediksi | Tebak Sehat | Tebak Diabetes |
|---|---|---|
| **Aktual Sehat** | 30.204 (TN) | 13.463 (FP) |
| **Aktual Diabetes** | 1.317 (FN) | 5.752 (TP) |

![Confusion matrix model binary](../output/figures/cm_binary.png)

Pembahasan confusion matrix di atas adalah sebagai berikut.

**True Positive sebanyak 5.752.** Ini adalah jumlah penderita diabetes yang berhasil
terdeteksi, setara dengan 81,37% dari total 7.069 penderita pada data uji.

**False Negative sebanyak 1.317.** Ini adalah penderita diabetes yang **lolos** karena
diprediksi sebagai orang sehat. Angka ini mewakili 18,63% penderita yang tidak
terdeteksi. Dalam konteks medis, inilah kesalahan yang paling berbahaya.

**False Positive sebanyak 13.463.** Ini adalah orang sehat yang salah diprediksi
sebagai penderita diabetes. Jumlahnya cukup besar, dan inilah penyebab rendahnya nilai
precision (0,2993). Secara praktis, angka ini berarti hanya sekitar 30% dari orang yang
dinyatakan positif benar-benar menderita diabetes, sementara 70% sisanya merupakan
kesalahan.

**Trade-off yang disengaja.** Besarnya angka false positive bukan merupakan kelemahan
yang tidak disadari, melainkan konsekuensi langsung dari penerapan bobot kelas.
Model secara sengaja dibuat "curiga berlebihan" agar tidak ada penderita diabetes yang
lolos. Strategi ini konsisten dengan prinsip skrining kesehatan: lebih baik melakukan
pemeriksaan lanjutan terhadap orang sehat daripada melewatkan seorang penderita
diabetes.

**ROC-AUC sebesar 0,8261** mengukur daya pembeda model pada seluruh rentang threshold,
sehingga tidak terpengaruh oleh pemilihan threshold 0,5. Nilai tersebut jauh di atas
tebakan acak (0,5). Namun ROC-AUC tetap terlalu murah hati pada data timpang, karena
sumbu *false positive rate* dibagi dengan 43.667 baris negatif, sehingga kesalahan pada
kelas minoritas nyaris tidak terlihat. Metrik yang lebih sesuai untuk kondisi ini adalah
PR-AUC, yang dibahas pada Bab 3.2.5.

### 3.2.3. Pengaruh Threshold terhadap Hasil Pengujian

Model binary mengeluarkan nilai probabilitas, dan keputusan akhir ditentukan oleh
sebuah threshold. Nilai threshold 0,5 hanyalah nilai *default*, bukan nilai yang
tentu paling sesuai. Seluruh angka pada Bab 3.2.2 dihitung memakai threshold 0,5
tersebut, sehingga berfungsi sebagai garis dasar pembanding. Untuk menguji apakah
nilai default itu sudah tepat, threshold divariasikan dari 0,30 hingga 0,80.

Penentuan threshold dilakukan menggunakan data validasi (15% dari data latih), bukan
data uji, agar hasil evaluasi akhir tetap jujur.

**Hasil pencarian threshold pada data validasi:**

| Threshold | Accuracy | Recall | F1-score |
|---|---|---|---|
| 0,30 | 0,5677 | 0,9342 | 0,3724 |
| 0,35 | 0,5996 | 0,9160 | 0,3859 |
| 0,40 | 0,6320 | 0,8967 | 0,4009 |
| 0,45 | 0,6699 | 0,8634 | 0,4180 |
| 0,50 | 0,7130 | 0,8199 | 0,4396 |
| 0,55 | 0,7550 | 0,7510 | 0,4570 |
| 0,60 | 0,7876 | 0,6833 | 0,4691 |
| **0,65** | 0,8136 | 0,6079 | **0,4724** |
| 0,70 | 0,8342 | 0,5251 | 0,4652 |
| 0,75 | 0,8496 | 0,4316 | 0,4408 |
| 0,80 | 0,8615 | 0,3086 | 0,3796 |

Tabel di atas memperlihatkan pola yang konsisten: menaikkan threshold menaikkan
accuracy dan F1-score, tetapi menurunkan recall secara tajam. F1-score mencapai puncak
pada threshold 0,65, kemudian menurun kembali. Titik optimum F1 memang berbeda dari
nilai default 0,5.

**Hasil penerapan pada data uji:**

| Threshold | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| 0,50 | 0,7087 | 0,2993 | **0,8137** | 0,4377 |
| **0,60** | **0,7841** | 0,3544 | 0,6687 | 0,4633 |
| 0,65 | 0,8093 | **0,3817** | 0,5947 | **0,4650** |

Menaikkan threshold dari 0,5 ke 0,6 menghasilkan:

- Accuracy naik dari 0,7087 menjadi 0,7841 (+7,54 poin persen)
- F1-score naik dari 0,4377 menjadi 0,4633 (+2,56 poin persen)
- Precision naik dari 0,2993 menjadi 0,3544 (+5,51 poin persen)
- **Recall turun** dari 0,8137 menjadi 0,6687 (-14,50 poin persen)

Menaikkan threshold lebih jauh ke 0,65 hanya menambah accuracy 2,52 poin persen dan
F1-score 0,17 poin persen, tetapi recall kembali turun 7,40 poin persen.

**Pemilihan threshold akhir.** Berdasarkan kedua tabel tersebut, **threshold 0,60
dipilih** sebagai konfigurasi utama, bukan 0,65 yang unggul tipis pada F1-score.
Alasannya adalah konteks penggunaan model. Selisih F1-score antara 0,60 dan 0,65 hanya
0,17 poin persen dan dapat dianggap tidak berarti, sedangkan selisih recall-nya mencapai
7,40 poin persen. Untuk keperluan skrining diabetes, recall merupakan metrik yang paling
kritis: penderita yang lolos (false negative) akan kehilangan kesempatan memperoleh
penanganan dini. Threshold 0,60 memberi keseimbangan yang lebih baik antara mengurangi
alarm palsu dan tetap mendeteksi sebagian besar penderita.

Secara statistik, perbedaan F1-score antara kedua threshold tersebut memang tidak dapat
dibedakan. Interval kepercayaan 95% F1-score pada threshold 0,60 adalah
**[0,4556; 0,4723]**, sedangkan pada threshold 0,65 adalah **[0,4564; 0,4738]**; kedua
rentang bertumpang tindih hampir seluruhnya (Bab 3.2.4). Argumentasi "F1-score 0,65 lebih
tinggi" karena itu tidak dapat dipertahankan. Pemilihan 0,60 dinyatakan sebagai
**kebijakan biaya**, bukan sebagai hasil optimasi angka: pada titik itu setiap tambahan
satu poin recall masih dianggap sepadan dengan tambahan alarm palsu yang ditimbulkannya,
sedangkan pada 0,65 tambahan tersebut sudah tidak sepadan karena 40,5% penderita lolos.
Pernyataan ini juga sejalan dengan sifat probabilitas model yang belum terkalibrasi
(Bab 3.2.8): angka 0,60 adalah tombol kebijakan, bukan pernyataan bahwa risiko seorang
pasien 60%. Nilai tersebut baru dapat ditafsirkan sebagai risiko setelah dikalibrasi,
dan pada skala terkalibrasi ambang 0,60 setara dengan risiko sekitar 19,55%.

Sebagai perbandingan, threshold default 0,5 memang memberi recall tertinggi (0,8137),
tetapi accuracy-nya hanya 0,7087 dan precision 0,2993. Pada threshold tersebut, sekitar
tujuh dari sepuluh orang yang dinyatakan berisiko ternyata sehat, sehingga beban
pemeriksaan lanjutan menjadi sangat besar. Threshold 0,60 menurunkan angka tersebut
tanpa mengorbankan terlalu banyak kemampuan deteksi.

Keputusan ini menunjukkan bahwa pemilihan threshold bukan semata-mata persoalan
mengoptimalkan satu angka, melainkan bergantung pada **biaya relatif dari setiap jenis
kesalahan** dalam konteks permasalahan yang dihadapi.

### 3.2.4. Interval Kepercayaan dan Ketidakpastian Hasil

Seluruh angka pada Bab 3.2.1 sampai 3.2.3 berasal dari satu kali pembagian data. Untuk
mengetahui seberapa besar angka tersebut dapat berubah apabila data uji diambil dari
sampel lain, dilakukan *bootstrap* 1.000 resampel pada data uji.

**Model binary (50.736 data uji):**

| Threshold | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| 0,50 | 0,7087 [0,7047; 0,7127] | 0,2993 [0,2927; 0,3057] | 0,8137 [0,8039; 0,8229] | 0,4377 [0,4297; 0,4451] |
| **0,60** | **0,7841 [0,7807; 0,7876]** | **0,3544 [0,3467; 0,3624]** | **0,6687 [0,6581; 0,6806]** | **0,4633 [0,4556; 0,4723]** |
| 0,65 | 0,8093 [0,8058; 0,8126] | 0,3817 [0,3725; 0,3907] | 0,5947 [0,5835; 0,6051] | 0,4650 [0,4564; 0,4738] |

**Model multi-class (2.723 data uji):**

| Metrik | Nilai | Interval kepercayaan 95% |
|---|---|---|
| Accuracy | 0,9240 | [0,9137; 0,9335] |
| F1-score (macro) | 0,9357 | [0,9265; 0,9440] |

Tiga hal dapat dibaca dari kedua tabel tersebut.

**Angka titik tunggal terlalu presisi untuk ditafsirkan.** Accuracy model multi-class
0,9240 bukan berarti performanya tepat 92,40%, melainkan berada di sekitar 91,4% sampai
93,4% apabila data uji diambil dari sampel lain. Selisih antar konfigurasi yang lebih
kecil daripada lebar interval tidak dapat dianggap sebagai perbedaan nyata.

**Threshold 0,60 dan 0,65 tidak dapat dibedakan.** Interval F1-score keduanya
bertumpang tindih hampir seluruhnya, sehingga keduanya setara secara statistik.
Sebaliknya, penurunan recall dari 0,6687 ke 0,5947 berada di luar rentang kebetulan
sampling: batas atas interval threshold 0,65 (0,6051) masih di bawah batas bawah interval
threshold 0,60 (0,6581). Perbedaan yang nyata terletak pada recall, bukan pada F1-score.
Temuan ini yang menjadi dasar perumusan pemilihan threshold sebagai kebijakan biaya pada
Bab 3.2.3.

**Interval yang sempit bukan jaminan model stabil.** *Bootstrap* hanya mengukur variasi
akibat pemilihan sampel uji. Ia tidak mengukur variasi akibat inisialisasi bobot dan
urutan data latih, karena model tidak dilatih ulang pada setiap resampel. Variasi
pelatihan tersebut diperiksa secara terpisah melalui pelatihan ulang pada Bab 3.2.7.

### 3.2.5. PR-AUC dan Lift pada Data Tidak Seimbang

Prevalensi diabetes pada data uji adalah **13,93%**, sehingga garis dasar PR-AUC bukan
0,5 melainkan 0,1393. Model memperoleh **PR-AUC 0,4181 [0,4083; 0,4284]**, yaitu sekitar
**tiga kali** garis dasar tersebut. Dengan threshold 0,60, precision 0,3544 dibandingkan
prevalensi 0,1393 menghasilkan **lift 2,54 kali**: orang yang ditandai model memiliki
kemungkinan diabetes sekitar 2,5 kali lebih besar daripada orang yang dipilih acak dari
populasi yang sama.

PR-AUC memberi gambaran yang jauh lebih jujur daripada ROC-AUC. Pada ROC-AUC, nilai
0,8261 terlihat hampir setara dengan model yang sangat baik, padahal pada kenyataannya
masih terdapat 8.611 alarm palsu dan 2.342 penderita yang terlewat. Ringkasan seluruh
konsekuensi praktis pada threshold 0,60:

| Kelompok | Jumlah |
|---|---|
| Penderita pada data uji | 7.069 |
| Penderita terdeteksi | 4.727 (66,87%) |
| Penderita terlewat | 2.342 (33,13%) |
| Alarm palsu | 8.611 |

Setiap satu penderita yang berhasil ditangkap memerlukan sekitar 1,8 alarm palsu
(8.611 dibagi 4.727). Angka ini dapat langsung dipakai untuk menghitung beban pemeriksaan
lanjutan apabila model diterapkan pada populasi nyata. Model layak dipakai sebagai alat
penyaring awal (*triage*), tetapi tidak layak dipakai sebagai alat diagnosis: satu dari
tiga penderita tetap lolos.

Pada dataset Dry Bean, PR-AUC macro 0,9815 dengan garis dasar sekitar 1/7 = 0,1429.
Kelas yang seimbang membuat PR-AUC dan ROC-AUC hampir sejalan, sehingga kesenjangan
keduanya di dataset diabetes bukan berasal dari kualitas model, melainkan dari sifat
kelas yang timpang.

### 3.2.6. Perbandingan dengan Model Pembanding

Model ANN dibandingkan dengan tiga model dari keluarga berbeda pada pembagian data,
scaler, dan bobot kelas yang sama. Seluruh model dievaluasi pada data uji yang sama.

**Dataset binary (threshold 0,50 untuk semua model):**

| Model                | Accuracy | Precision | Recall | F1     | PR     | ROC    |
|:---------------------|---------:|----------:|-------:|-------:|-------:|-------:|
| ANN | 0,7087 | 0,2993 | 0,8137 | 0,4377 | 0,4181 | 0,8261 |
| ANN, ambang 0,60 | 0,7841 | 0,3544 | 0,6687 | 0,4633 | 0,4181 | 0,8261 |
| Logistik | 0,7315 | 0,3107 | 0,7611 | 0,4413 | 0,3926 | 0,8196 |
| Pohon $d$=10 | 0,7040 | 0,2917 | 0,7872 | 0,4256 | 0,3925 | 0,8061 |
| HistGB | 0,7186 | 0,3049 | 0,7971 | 0,4411 | **0,4231** | **0,8269** |

Keterangan: PR = PR-AUC; ROC = ROC-AUC; Logistik = regresi logistik dengan
`class_weight=balanced`; Pohon $d$=10 = pohon keputusan dengan kedalaman maksimum 10;
HistGB = gradient boosting (`HistGradientBoostingClassifier`, 200 iterasi).

**Dataset multi-class:**

| Model | Accuracy | F1 (macro) | PR-AUC | ROC-AUC (OvR) |
|---|---|---|---|---|
| ANN (64--32) | **0,9240** | **0,9357** | 0,9815 | 0,9956 |
| Regresi logistik | 0,9214 | 0,9335 | 0,9788 | 0,9948 |
| Pohon keputusan (kedalaman 10) | 0,9071 | 0,9208 | 0,8988 | 0,9680 |
| Gradient boosting (HistGB) | 0,9221 | 0,9344 | **0,9802** | 0,9951 |

Hasil ini mengubah kesimpulan yang dapat diambil secara jujur.

**ANN tidak unggul secara arsitektur pada data tabular.** Pada dataset binary dengan
threshold yang sama (0,50), F1-score ANN 0,4377 justru berada di bawah regresi logistik
(0,4413) dan gradient boosting (0,4411). PR-AUC ANN 0,4181 berada di bawah gradient
boosting (0,4231), dan ROC-AUC keduanya berbeda 0,0008. Seluruh selisih tersebut jauh
lebih kecil daripada lebar interval kepercayaan (Bab 3.2.4), sehingga keempat model dapat
dinyatakan setara pada dataset ini. Pada dataset Dry Bean, ANN unggul 0,0022 atas regresi
logistik dan 0,0013 atas gradient boosting, juga di dalam rentang kebetulan sampling.

**Perbaikan performa berasal dari penanganan data, bukan dari kedalaman jaringan.**
Model yang sama tanpa bobot kelas memperoleh recall 0,1382; dengan bobot kelas recall
naik menjadi 0,8137. Perubahan sebesar 67,55 poin persen itu berasal dari satu baris
`class_weight`, bukan dari penambahan layer. Sementara itu, perubahan arsitektur hanya
menggeser performa 0,40 poin persen (Bab 3.1.4). Temuan ini konsisten dengan literatur
yang menyatakan bahwa pada data tabular, ansambel pohon sering menyamai atau mengungguli
jaringan saraf, dan bahwa kualitas fitur serta penanganan ketidakseimbangan lebih
menentukan daripada kapasitas model.

**ANN tetap relevan sebagai objek kajian tugas.** Pemilihan ANN bukan karena ia model
terbaik untuk data tabular, melainkan karena tugas ini mengkaji ANN. Perbandingan di atas
memberi konteks yang jujur: ANN mencapai performa setara dengan model standar pada kedua
dataset, sehingga implementasinya dapat dinyatakan benar. Klaim yang tidak dapat
dipertahankan adalah bahwa ANN lebih unggul daripada model lain pada data ini.

### 3.2.7. Pemeriksaan Kebocoran Duplikat

Dataset CDC Diabetes memuat **24.206 baris duplikat identik** dari 253.680 baris. Karena
pembagian data dilakukan secara acak, sebagian baris uji memiliki kembaran identik di
data latih: **6.836 dari 50.736 baris uji (13,47%)**. Kondisi ini berpotensi membuat skor
terlihat lebih baik daripada kemampuan generalisasi sebenarnya.

Untuk mengujinya, seluruh baris duplikat dibuang sebelum pembagian data, lalu model
dilatih ulang dengan konfigurasi identik. Data menyusut menjadi 229.474 baris, dengan
183.579 baris latih dan 45.895 baris uji.

| Aspek | Model asli | Setelah duplikat dibuang |
|---|---|---|
| Baris dataset | 253.680 | 229.474 |
| Baris uji | 50.736 | 45.895 |
| Prevalensi kelas positif | 0,1393 | 0,1529 |
| PR-AUC | 0,4181 | **0,4423** |
| ROC-AUC | 0,8261 | 0,8185 |
| F1-score (threshold 0,50) | 0,4377 | 0,4499 |
| F1-score (threshold 0,60) | 0,4633 | **0,4738** |
| Threshold terbaik pada data uji | 0,67 | 0,62 |

Skor tidak turun setelah duplikat dibuang. PR-AUC dan F1-score justru sedikit naik,
sedangkan ROC-AUC sedikit turun; ketiganya berada dalam rentang variasi yang wajar.
Kesimpulan yang dapat diambil: **kebocoran duplikat tidak menggelembungkan hasil** pada
dataset ini. Keputusan mempertahankan duplikat dengan alasan bahwa data berasal dari
kuesioner populasi tidak merusak keabsahan evaluasi.

Dua catatan perlu disertakan. Pertama, prevalensi naik dari 0,1393 menjadi 0,1529 karena
duplikat paling banyak berasal dari kelas mayoritas, sehingga komposisi data setelah
pembersihan berbeda. Kedua, pelatihan ulang hanya dilakukan satu kali; perbedaan kecil
antara kedua kolom dapat berasal dari inisialisasi bobot, bukan dari pembersihan
duplikat. Yang dapat dipastikan adalah tidak adanya penurunan skor yang besar, bukan
kesetaraan yang presisi.

Pemeriksaan yang sama pada dataset Dry Bean tidak dilakukan karena tumpang tindihnya
sangat kecil: 23 dari 2.723 baris uji (0,84%), dengan total 68 baris duplikat pada
seluruh dataset.

### 3.2.8. Kalibrasi Probabilitas

Model binary dilatih tanpa fungsi kerugian yang mendorong kalibrasi, sehingga nilai
keluarannya perlu diperiksa sebelum ditafsirkan sebagai probabilitas.

| Ukuran | Sebelum kalibrasi | Setelah *Platt scaling* |
|---|---|---|
| Rata-rata probabilitas keluaran | 0,3776 | -- |
| Proporsi penderita sebenarnya | 0,1393 | -- |
| Brier score | 0,1780 | **0,0977** |
| Expected Calibration Error | 0,2382 | **0,0034** |

Rata-rata probabilitas keluaran model adalah 0,3776, sedangkan proporsi penderita
sebenarnya hanya 0,1393. Model memberi skor hampir **2,71 kali** lebih tinggi daripada
kenyataan, sehingga bersifat *overconfident*. ECE 0,2382 memperkuat temuan tersebut:
selisih rata-rata antara keyakinan dan akurasi nyata mencapai 23,82 poin persen.

Setelah *Platt scaling* dilatih pada data validasi, Brier score turun dari 0,1780 menjadi
0,0977 dan ECE turun menjadi 0,0034. Kalibrasi tidak mengubah urutan prediksi karena
bersifat monoton, sehingga ROC-AUC dan PR-AUC tidak berubah. Yang berubah adalah makna
angka: pada skala terkalibrasi, threshold 0,60 setara dengan risiko sekitar **19,55%**,
bukan 60%.

Konsekuensinya untuk penggunaan model ada dua. Untuk keperluan skrining, keluaran model
cukup dipakai sebagai peringkat dan threshold sebagai tombol kebijakan, sehingga
kalibrasi tidak wajib. Untuk keperluan menampilkan risiko kepada pasien atau tenaga
medis, kalibrasi wajib dilakukan lebih dahulu agar angka yang ditampilkan tidak
menyesatkan.

### 3.2.9. Analisis Perbandingan Kedua Dataset

| Aspek | Dry Bean (multi-class) | CDC Diabetes (binary) |
|---|---|---|
| Accuracy | 0,9240 [0,9137; 0,9335] | 0,7087 [0,7047; 0,7127] |
| F1-score | 0,9357 (macro) [0,9265; 0,9440] | 0,4377 |
| ROC-AUC | 0,9956 (OvR) | 0,8261 |
| PR-AUC | 0,9815 | 0,4181 [0,4083; 0,4284] |
| Jumlah kelas | 7 | 2 |
| Garis dasar kelas | 1/7 = 0,1429 | 0,1393 |
| Kesulitan utama | Tumpang tindih SIRA--DERMASON | Ketidakseimbangan kelas dan fitur tumpang tindih |
| Faktor penentu performa | Kualitas ciri geometris | Kualitas indikator kesehatan |
| Selisih terhadap model pembanding terbaik | ANN unggul 0,0013 (gradient boosting) | ANN tertinggal 0,0050 pada PR-AUC (gradient boosting) |

Perbedaan performa yang mencolok antara kedua model bukan disebabkan oleh kualitas
implementasi ANN yang berbeda, melainkan oleh sifat data yang dihadapi.

Pada dataset Dry Bean, setiap kelas memiliki karakteristik geometris yang terukur
secara jelas dan berbeda. Biji kacang dari varietas yang berbeda memang memiliki ukuran,
bentuk, dan proporsi yang berbeda secara fisik. Karena itu, fitur seperti `Area`,
`Perimeter`, dan `Eccentricity` mampu memisahkan kelas dengan baik. Angka ROC-AUC
0,9956 menunjukkan hampir tidak ada tumpang tindih antar kelas dalam ruang fitur.

Pada dataset CDC Diabetes, situasinya berbeda secara mendasar. Fitur-fitur yang
tersedia hanyalah indikator kesehatan umum seperti tekanan darah tinggi, kolesterol
tinggi, status merokok, dan indeks massa tubuh. Dua orang dengan profil kesehatan yang
sama persis dapat memiliki status diabetes yang berbeda, karena status diabetes
dipengaruhi oleh banyak faktor lain yang tidak tercatat dalam dataset, seperti riwayat
keluarga, pola makan spesifik, dan faktor genetik. Karena itu, terdapat batas atas
performa yang tidak dapat dilampaui oleh model apa pun yang hanya menggunakan 21 fitur
tersebut.

Hal ini diperkuat oleh hasil eksperimen arsitektur pada Bab 3.1.4, yang menunjukkan
bahwa penambahan kapasitas model tidak menghasilkan perbaikan berarti. Performa model
dibatasi oleh **informasi yang tersedia pada data**, bukan oleh kapasitas komputasi
model.

Perbandingan dengan model pembanding pada Bab 3.2.6 menguatkan penafsiran tersebut.
Regresi logistik yang hanya memiliki 22 parameter pada dataset binary mencapai F1-score
0,4413, sedangkan ANN dengan 3.521 parameter mencapai 0,4377 pada threshold yang sama.
Gradient boosting menyamai ANN pada kedua dataset. Apabila perbedaan performa antar
dataset berasal dari kapasitas model, model yang lebih besar seharusnya jauh lebih baik.
Kenyataannya keempat keluarga model berhenti pada angka yang berdekatan, sehingga yang
membedakan kedua dataset adalah **kualitas sinyal pada fitur**, bukan pilihan arsitektur.

\newpage

# Bab 4. Kesimpulan

## 4.1. Kesimpulan

Berdasarkan seluruh tahapan eksperimen yang telah dilakukan, dapat ditarik beberapa
kesimpulan sebagai berikut.

**1. Model ANN berhasil dibangun untuk kedua jenis klasifikasi.** Satu fungsi pembangun
model yang sama (`build_ann()`) dapat digunakan untuk kedua dataset dengan hanya
mengubah tiga parameter: jumlah neuron keluaran, fungsi aktivasi keluaran, dan fungsi
kerugian. Untuk kasus multi-class digunakan 7 neuron keluaran dengan softmax dan
categorical cross-entropy, sedangkan untuk kasus binary digunakan 1 neuron keluaran
dengan sigmoid dan binary cross-entropy.

**2. Model multi-class mencapai performa yang baik.** Pada dataset Dry Bean, model
memperoleh accuracy 0,9240, F1-score macro 0,9357, dan ROC-AUC 0,9956. Kelas BOMBAY
terklasifikasi sempurna, sedangkan SIRA dan DERMASON merupakan kelas yang paling sering
tertukar karena kemiripan karakteristik geometrisnya.

**3. Penanganan data tidak seimbang melalui bobot kelas memberikan dampak yang
signifikan pada model binary.** Tanpa bobot kelas, model memperoleh accuracy 0,8640
tetapi recall hanya 0,1382, yang berarti 86% penderita diabetes tidak terdeteksi.
Dengan bobot kelas, accuracy turun menjadi 0,7087 tetapi recall naik menjadi 0,8137.
Untuk konteks skrining kesehatan, konfigurasi dengan bobot kelas merupakan pilihan yang
lebih tepat.

**4. Accuracy bukan metrik yang memadai untuk data tidak seimbang.** Hasil eksperimen
menunjukkan secara langsung bahwa model dengan accuracy lebih tinggi (0,8640) justru
memiliki kemampuan deteksi yang jauh lebih buruk. Evaluasi model pada data tidak
seimbang harus melibatkan recall, F1-score, dan ROC-AUC secara bersamaan.

**5. Peningkatan kapasitas model tidak menghasilkan perbaikan yang berarti.** Tiga
konfigurasi arsitektur diuji, dan seluruhnya menghasilkan performa dalam kisaran
0,9214--0,9254, dengan selisih maksimum hanya 0,40 poin persen. Penambahan layer
ketiga tidak memberi perbaikan yang berarti. Hal ini membuktikan bahwa batas performa
ditentukan oleh kualitas fitur pada dataset, bukan oleh kapasitas jaringan.

**6. Optimasi threshold adalah keputusan kebijakan biaya, bukan optimasi angka.**
Dengan menaikkan threshold dari 0,5 menjadi 0,6, accuracy meningkat 7,54 poin persen dan
F1-score meningkat 2,56 poin persen, tetapi recall turun 14,50 poin persen. Interval
kepercayaan 95% F1-score pada threshold 0,60 ([0,4556; 0,4723]) dan 0,65
([0,4564; 0,4738]) bertumpang tindih hampir seluruhnya, sehingga keduanya setara secara
statistik. Perbedaan yang nyata hanya pada recall. Threshold 0,60 dipilih karena pada
titik itu tambahan recall masih sepadan dengan tambahan alarm palsu, sehingga pernyataan
yang tepat adalah "0,60 dipilih berdasarkan biaya relatif kesalahan", bukan "0,60
memaksimalkan F1-score".

**7. Standardisasi fitur dan pencegahan kebocoran data merupakan tahap yang krusial.**
Standardisasi terbukti penting pada dataset Dry Bean yang memiliki rentang nilai fitur
sangat berbeda (dari 0,001 hingga 251.082). Penerapan `fit_transform()` pada data latih
dan `transform()` pada data uji telah diverifikasi melalui atribut `n_samples_seen_`,
dan hasilnya memastikan tidak terjadi kebocoran data.

**8. ANN tidak unggul secara arsitektur dibandingkan model standar pada data tabular.**
Pada dataset binary dengan threshold yang sama, F1-score ANN (0,4377) setara dengan
regresi logistik (0,4413), pohon keputusan (0,4256), dan gradient boosting (0,4411).
PR-AUC ANN 0,4181 hanya terpaut 0,0050 dari gradient boosting. Pada dataset Dry Bean,
ANN unggul 0,0013 atas gradient boosting dan 0,0022 atas regresi logistik. Seluruh
selisih tersebut berada di dalam interval kepercayaan, sehingga tidak dapat dianggap
sebagai keunggulan. Perbaikan performa yang berarti pada penelitian ini berasal dari
bobot kelas dan pemilihan threshold, bukan dari arsitektur jaringan.

**9. PR-AUC dan lift memberi ukuran yang lebih jujur daripada ROC-AUC pada kelas
timpang.** ROC-AUC 0,8261 terlihat baik, tetapi PR-AUC hanya 0,4181 dengan garis dasar
prevalensi 0,1393, dan lift precision 2,54 kali. Pada threshold 0,60, model mendeteksi
4.727 dari 7.069 penderita dengan konsekuensi 8.611 alarm palsu. Model layak dipakai
sebagai alat penyaring awal, tetapi belum layak sebagai alat diagnosis.

**10. Kebocoran duplikat tidak menggelembungkan hasil.** Sebanyak 13,47% baris uji
memiliki kembaran identik di data latih. Setelah seluruh duplikat dibuang dan model
dilatih ulang, PR-AUC justru naik dari 0,4181 menjadi 0,4423 dan F1-score threshold 0,60
naik dari 0,4633 menjadi 0,4738, sedangkan ROC-AUC turun dari 0,8261 menjadi 0,8185.
Tidak ada penurunan skor yang berarti, sehingga keputusan mempertahankan duplikat tidak
merusak keabsahan evaluasi.

**11. Probabilitas keluaran model belum terkalibrasi.** Rata-rata probabilitas 0,3776
hampir tiga kali lipat proporsi penderita sebenarnya (0,1393), dengan ECE 0,2382. Setelah
*Platt scaling*, Brier score turun dari 0,1780 menjadi 0,0977 dan ECE menjadi 0,0034.
Nilai probabilitas hanya dapat dipakai sebagai peringkat sebelum dikalibrasi; pada skala
terkalibrasi threshold 0,60 setara dengan risiko 19,55%.

**12. Ketidakpastian hasil telah diukur.** Interval kepercayaan 95% untuk accuracy model
multi-class adalah [0,9137; 0,9335] dan untuk F1-score macro [0,9265; 0,9440]. Pada model
binary, interval accuracy [0,7047; 0,7127] dan F1-score [0,4297; 0,4451]. Seluruh
perbandingan antar konfigurasi pada laporan ini ditafsirkan dengan memperhatikan lebar
interval tersebut.

## 4.2. Saran

Berdasarkan pengalaman selama eksperimen, beberapa saran dapat diajukan untuk
pengembangan selanjutnya.

**Peningkatan kualitas data.** Mengingat performa model dibatasi oleh kualitas fitur,
upaya peningkatan performa yang paling menjanjikan bukanlah mengubah arsitektur, tetapi
memperkaya data. Pada dataset CDC Diabetes, penambahan fitur seperti riwayat keluarga,
hasil pemeriksaan laboratorium (glukosa darah, HbA1c), dan pola makan akan jauh lebih
berdampak daripada menambah layer atau neuron.

**Eksplorasi teknik penanganan data tidak seimbang lainnya.** Selain bobot kelas,
teknik lain seperti SMOTE (*Synthetic Minority Over-sampling Technique*) atau
kombinasi *oversampling* dan *undersampling* dapat diuji untuk melihat apakah mampu
memberikan keseimbangan yang lebih baik antara precision dan recall.

**Pencarian hyperparameter yang sistematis.** Eksperimen pada tugas ini masih bersifat
manual dan terbatas pada beberapa konfigurasi. Penggunaan teknik seperti *grid search*
atau *random search* dapat membantu menemukan kombinasi hyperparameter yang lebih
optimal, meskipun hasil eksperimen arsitektur menunjukkan bahwa ruang perbaikan yang
tersedia cukup sempit.

**Evaluasi dengan data eksternal.** Model yang telah dilatih sebaiknya diuji pada
dataset dari sumber dan periode yang berbeda untuk mengukur kemampuan generalisasi
secara lebih objektif. Model yang dilatih pada data BRFSS 2015 belum tentu memiliki
performa yang sama pada data populasi Indonesia, misalnya.

**Validasi silang berulang.** Evaluasi pada tugas ini memakai satu kali pembagian data,
sehingga interval kepercayaan hanya mencakup variasi sampel uji. *Bootstrap* tidak
mengukur variasi akibat inisialisasi bobot dan urutan data latih. Validasi silang
5 lipatan yang diulang beberapa kali (*repeated stratified k-fold*) dapat memisahkan
kedua sumber variasi tersebut dan memberi perkiraan performa yang lebih kokoh.

**Pembelajaran peka biaya secara eksplisit.** Pemilihan threshold 0,60 saat ini
dirumuskan sebagai kebijakan biaya tanpa matriks biaya yang eksplisit. Apabila biaya
satu false negative dan satu false positive dapat dikuantifikasi dari data layanan
kesehatan, ambang optimal dapat diturunkan langsung dari matriks tersebut, dan keputusan
tidak lagi bergantung pada penilaian subjektif.

**Kalibrasi pada model multi-class.** Kalibrasi baru diterapkan pada model binary.
Model multi-class dengan softmax juga cenderung *overconfident*; *temperature scaling*
dapat diuji untuk memperbaiki ECE-nya apabila probabilitas per kelas hendak dilaporkan.
