# Model Klasifikasi Binary & Multiclass — ANN

Proyek klasifikasi menggunakan Artificial Neural Network (ANN) pada dataset tabular,
dibangun dengan Python + TensorFlow/Keras.

**Mata kuliah:** Inteligensi Buatan — Semester Ganjil 2026/2027
**Institut Teknologi Sumatera — Teknik Informatika**

---

## Daftar Isi

1. [Ringkasan Tugas](#ringkasan-tugas)
2. [Struktur Folder](#struktur-folder)
3. [Apa itu `.venv`?](#apa-itu-venv)
4. [Persiapan dari Nol (Instalasi)](#persiapan-dari-nol-instalasi)
5. [Cara Menjalankan](#cara-menjalankan)
6. [Penjelasan File](#penjelasan-file)
7. [Dataset](#dataset)
8. [Library Inti yang Dipakai](#library-inti-yang-dipakai)
9. [Perkakas Terpasang](#perkakas-terpasang)
10. [Troubleshooting](#troubleshooting)

---

## Ringkasan Tugas

| Komponen | Keterangan |
|---|---|
| Model | ANN (bukan LLM), klasifikasi |
| Dataset | 2 buah: 1 binary-class + 1 multi-class |
| Deliverable 1 | PDF hasil export `.ipynb` |
| Deliverable 2 | Laporan 4 bab (PDF) |
| Deliverable 3 | Video presentasi ≤15 menit di YouTube |
| Deadline | 12 Desember 2026, 23.59 WIB |

**Format laporan:** Times New Roman 12pt, spasi 1.5, margin Atas 2.5cm / Bawah 2.5cm / Kiri 3cm / Kanan 2.5cm

**Format penamaan file:**

- `NamaKelompok_NIM1_NIM2_NIM3_ModelANN.pdf`
- `NamaKelompok_NIM1_NIM2_NIM3_Laporan.pdf`

---

## Struktur Folder

```
model-klasifikasi-ann/
├── README.md               Dokumentasi ini (versi teks)
├── README.pdf              Dokumentasi ini (versi PDF, untuk dibaca/dicetak)
├── requirements-lock.txt   Daftar 140 paket + versi persisnya (untuk instalasi ulang)
├── .venv/                  Environment Python terisolasi (DIBUAT SENDIRI, tidak ikut repo)
├── dataset/                Data
│   ├── *.zip                   Arsip asli — sumber dataset, ikut repo
│   └── extracted/              Hasil ekstrak (DIBUAT SENDIRI, tidak ikut repo)
├── notebooks/              Tempat kerja utama — file .ipynb
├── src/                    Kode bantu yang dipakai ulang
├── output/                 Hasil otomatis dari kode
│   ├── figures/                Grafik untuk laporan
│   ├── models/                 Model tersimpan
│   └── reports/                Hasil export PDF
├── laporan/                Dokumen akhir yang dikumpulkan
├── deliverables/           PDF final siap kumpul (sudah dinamai sesuai format)
└── docs/                   Referensi & panduan
```

> 💡 **`README.pdf`** dibuat otomatis dari `README.md`. Setiap kali kamu mengubah
> `README.md`, jalankan `python src\build_readme_pdf.py` untuk memperbarui PDF-nya.

> ℹ️ Dua folder **tidak ikut di GitHub**: `.venv/` (±2 GB, berisi path absolut) dan
> `dataset/extracted/` (data hasil ekstrak). Keduanya dibuat sendiri lewat
> [Persiapan dari Nol](#persiapan-dari-nol-instalasi).

### Fungsi tiap folder

| Folder | Fungsi | Kamu sentuh? |
|---|---|---|
| `.venv/` | Menyimpan Python + semua library. Seperti "mesin" — dipakai, tidak dibuka. | ❌ Jangan |
| `dataset/` | Bahan mentah. `*.zip` = arsip asli, `extracted/` = yang dibaca kode. | 📖 Baca saja |
| `notebooks/` | **Tempat kerja utama.** Di sini kamu tulis kode, latih model, lihat grafik. | ✅ **Sering** |
| `src/` | Fungsi bantu (`utils.py`) supaya tidak nulis kode sama dua kali. | ⚙️ Kadang |
| `output/figures/` | Grafik tersimpan otomatis. Ambil dari sini untuk laporan. | ✅ **Sering** |
| `output/models/` | Model hasil training (`.keras`). | 📖 Baca saja |
| `output/reports/` | PDF hasil export notebook. | 📖 Baca saja |
| `laporan/` | File laporan akhir (Word/LaTeX/PDF). | ✅ **Sering** |
| `docs/` | Spesifikasi dari dosen + panduan environment. | 📖 Baca saja |

> **Sehari-hari kamu hanya perlu buka 2 folder:** `notebooks/` dan `output/figures/`.
> Sisanya berjalan otomatis atau dibuka sekali-sekali saja.

---

## Apa itu `.venv`?

`.venv` adalah singkatan dari **Virtual Environment** (lingkungan virtual Python).

### Masalah yang diselesaikan

Bayangkan kamu punya proyek lain yang butuh `numpy` versi lama, sedangkan tugas ini
butuh `numpy` versi baru. Kalau semua library diinstall ke **satu** Python global,
kedua proyek akan saling menimpa dan rusak.

Virtual environment menyelesaikannya: setiap proyek punya **Python dan library sendiri
yang terisolasi**.

### Isi `.venv`

| Item | Isi |
|---|---|
| Ukuran | ± **2 GB** |
| Jumlah file | ± **39.400** file |
| Jumlah package | **143** (termasuk dependensi otomatis) |
| `Lib/` | Semua library (TensorFlow, pandas, matplotlib, dll) |
| `Scripts/` | Executable: `python.exe`, `jupyter.exe`, `jupyter-lab.exe` |
| `pyvenv.cfg` | Metadata: Python 3.12.10, dibuat oleh `uv` |
| `include-system-site-packages = false` | Artinya **terisolasi penuh** dari Python global |

> ℹ️ **`.venv` ini tidak punya `pip`.** Itu normal — `uv` sengaja tidak memasang pip
> karena `uv pip` lebih cepat. Jadi perintah `python -m pip ...` akan error
> *"No module named pip"*. Gunakan `uv pip` sebagai gantinya (lihat di bawah).

### Kenapa ukurannya besar?

Karena TensorFlow sendirian sudah ±600 MB (dia bawa library komputasi numerik +
dukungan CPU). Total 2 GB itu normal untuk proyek deep learning.

### Aturan penting

✅ **Boleh:** pakai, aktifkan, install library baru ke dalamnya
❌ **Jangan:** hapus isinya satu per satu, atau edit file di dalamnya manual
🔄 **Kalau rusak:** hapus seluruh folder `.venv`, lalu buat ulang (perintah di bawah)

### Cara membuat ulang kalau rusak

```powershell
uv venv .venv --python 3.12
uv pip install -r requirements-lock.txt --python .venv\Scripts\python.exe
```

Kalau hanya ingin versi terbaru (tanpa mengunci versi):

```powershell
uv venv .venv --python 3.12
uv pip install pandas numpy scikit-learn matplotlib seaborn tensorflow jupyter `
  ipykernel nbconvert nbformat jupyterlab imbalanced-learn openpyxl xlrd scipy `
  joblib tqdm --python .venv\Scripts\python.exe
```

Setelah membuat ulang, daftarkan kembali kernel-nya:

```powershell
.\.venv\Scripts\python.exe src\fix_kernel.py
```

### Cara install package baru

Karena tidak ada `pip`, gunakan `uv`:

```powershell
uv pip install NAMA_PACKAGE --python .venv\Scripts\python.exe
```

Untuk melihat semua package yang terpasang:

```powershell
uv pip list --python .venv\Scripts\python.exe
```

---

## Persiapan dari Nol (Instalasi)

Bagian ini untuk **komputer baru** yang belum punya apa pun. Ikuti berurutan.
Kalau kamu hanya ingin menjalankan proyek di komputer yang environment-nya sudah ada,
langsung lompat ke [Cara Menjalankan](#cara-menjalankan).

Total waktu instalasi ± **20–30 menit**, sebagian besar habis untuk mengunduh
TensorFlow (±600 MB).

### Ringkasan perkakas yang perlu dipasang

| # | Perkakas | Gunanya | Wajib? |
|---|---|---|---|
| 1 | **Git** | Mengunduh (clone) proyek dari GitHub | ✅ Wajib |
| 2 | **uv** | Membuat `.venv` + memasang library Python | ✅ Wajib |
| 3 | **Python 3.12** | Bahasa pemrograman proyek ini | ✅ Wajib |
| 4 | **Google Chrome** | Mencetak notebook jadi PDF A4 | ⚠️ Untuk export PDF |
| 5 | **Pandoc** | Mengubah laporan `.md` → PDF | ⚠️ Untuk build laporan |
| 6 | **MiKTeX** | Mesin LaTeX untuk PDF laporan | ⚠️ Untuk build laporan |

> ℹ️ Nomor 4–6 hanya dibutuhkan kalau kamu mau **membangun ulang** PDF. Kalau cuma
> ingin menjalankan notebook dan melihat hasil eksperimen, cukup nomor 1–3.

### Langkah 1 — Buka PowerShell

Tekan `Win`, ketik **PowerShell**, lalu buka. Semua perintah di bawah dijalankan
di jendela ini.

### Langkah 2 — Pasang Git, uv, dan Python

Cara termudah di Windows 11 adalah **winget** (sudah terpasang otomatis di Windows 11).

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
```

> **`uv` sekaligus memasang Python.** Kamu tidak perlu mengunduh Python manual dari
> python.org. Perintah `uv python install 3.12` di Langkah 4 akan mengurusnya.

**Kalau `winget` tidak ada** (Windows 10 lama), pasang manual:

| Perkakas | Unduh di | Catatan |
|---|---|---|
| Git | <https://git-scm.com/download/win> | Klik *Next* terus sampai selesai |
| uv | <https://docs.astral.sh/uv/getting-started/installation/> | Ikuti perintah PowerShell di halaman itu |

**Setelah memasang, tutup PowerShell lalu buka lagi.** Ini wajib — kalau tidak,
perintah `git` dan `uv` belum dikenali.

Cek berhasil:

```powershell
git --version
uv --version
```

Kalau keduanya menampilkan nomor versi, lanjut.

### Langkah 3 — Unduh proyek dari GitHub

```powershell
cd "$HOME\Documents"
git clone https://github.com/Belliond/model-klasifikasi-ann.git
cd model-klasifikasi-ann
```

Sekarang kamu berada di folder proyek. Cek isinya:

```powershell
dir
```

Harus terlihat `README.md`, `notebooks`, `src`, `dataset`, `laporan`, dan
`requirements-lock.txt`.

> ⚠️ **Jangan** menyalin folder proyek lewat flashdisk lalu berharap `.venv` ikut
> jalan. Folder `.venv` menyimpan path absolut, jadi **selalu** buat ulang `.venv`
> di komputer baru (Langkah 4). Itu sebabnya `.venv` tidak ikut di-commit ke GitHub.

### Langkah 4 — Buat environment Python

```powershell
uv python install 3.12
uv venv .venv --python 3.12
```

Perintah pertama memasang Python 3.12 (kalau belum ada). Perintah kedua membuat
folder `.venv` yang terisolasi.

### Langkah 5 — Pasang semua library

Cara **paling aman**: pasang persis versi yang dipakai proyek ini, supaya hasil
eksperimen sama.

```powershell
uv pip install -r requirements-lock.txt --python .venv\Scripts\python.exe
```

Proses ini mengunduh ± **140 paket** (dominan TensorFlow ±600 MB). Butuh koneksi
stabil; kalau terputus, jalankan ulang perintah yang sama — `uv` melanjutkan dari
yang sudah terunduh.

<details>
<summary><b>Alternatif:</b> pasang tanpa mengunci versi (lebih cepat, versi bisa beda)</summary>

```powershell
uv pip install pandas numpy scikit-learn matplotlib seaborn tensorflow jupyter `
  ipykernel nbconvert nbformat jupyterlab imbalanced-learn openpyxl xlrd scipy `
  joblib tqdm --python .venv\Scripts\python.exe
```

Hasilnya biasanya sama, tapi versi library bisa lebih baru. Gunakan
`requirements-lock.txt` kalau kamu ingin angka eksperimen identik dengan laporan.

</details>

### Langkah 6 — Daftarkan kernel Jupyter

Agar notebook bisa memakai `.venv`, daftarkan sebagai kernel bernama
**"Python (Tubes AI)"**:

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user `
  --name tubes-ai --display-name "Python (Tubes AI)"
```

Atau pakai skrip yang sudah disediakan (sekaligus memperbaiki path kalau folder
proyek pernah dipindah/di-rename):

```powershell
.\.venv\Scripts\python.exe src\fix_kernel.py
```

### Langkah 7 — Ekstrak dataset

File dataset di repo masih berbentuk `.zip`, jadi harus diekstrak dulu.
Folder `dataset\extracted\` **tidak** ikut di-commit (ukurannya besar), jadi
langkah ini wajib.

```powershell
New-Item -ItemType Directory -Force -Path dataset\extracted\cdc_diabetes, dataset\extracted\dry_bean
Expand-Archive dataset\diabetes.zip -DestinationPath dataset\extracted\cdc_diabetes -Force
Expand-Archive "dataset\dry+bean+dataset.zip" -DestinationPath dataset\extracted\dry_bean -Force
```

Cek hasilnya:

```powershell
dir dataset\extracted\cdc_diabetes
dir dataset\extracted\dry_bean\DryBeanDataset
```

Yang harus ada:

| Folder | File yang dibutuhkan kode |
|---|---|
| `dataset\extracted\cdc_diabetes\` | `diabetes_binary_health_indicators_BRFSS2015.csv` |
| `dataset\extracted\dry_bean\DryBeanDataset\` | `Dry_Bean_Dataset.xlsx` |

> ℹ️ Proyek ini hanya memakai **2 dari 5** dataset yang disediakan. Tiga sisanya
> (Obesity, Phishing, Students Dropout) tidak diperlukan untuk menjalankan notebook
> utama, jadi tidak disertakan di repo.

### Langkah 8 — Pasang perkakas PDF (opsional)

Hanya kalau kamu perlu membangun ulang PDF. Lewati kalau tidak.

```powershell
winget install --id Google.Chrome -e
winget install --id JohnMacFarlane.Pandoc -e
winget install --id MiKTeX.MiKTeX -e
```

**Penting untuk MiKTeX:** saat pertama kali dipakai, ia akan menanyakan setelan
*"Install missing packages on-the-fly"*. Pilih **Yes**. Kalau tidak, build laporan
akan menggantung menunggu konfirmasi.

**Pandoc dan MiKTeX tidak otomatis masuk PATH.** Skrip build sudah menanganinya,
tapi kalau kamu ingin memanggil `pandoc` langsung dari terminal, tambahkan sekali:

```powershell
$miktex = "$env:LOCALAPPDATA\Programs\MiKTeX\miktex\bin\x64"
$env:PATH = "$env:LOCALAPPDATA\Pandoc;$miktex;$env:PATH"
```

### Langkah 9 — Verifikasi instalasi

Ini langkah paling penting: memastikan semua library benar-benar terbaca.

```powershell
.\.venv\Scripts\python.exe src\check_env.py
```

Semua baris harus berawalan **`OK`**. Kalau ada `FAIL`, lihat bagian
[Troubleshooting](#troubleshooting).

Lalu tes dataset sudah terbaca:

```powershell
.\.venv\Scripts\python.exe src\smoke_test.py
```

Kalau muncul shape kedua dataset dan distribusi kelasnya, instalasi **selesai**.
Lanjut ke [Cara Menjalankan](#cara-menjalankan).

### Ringkasan perintah (copy-paste sekaligus)

Untuk yang sudah berpengalaman, ini seluruh rangkaian Langkah 2–9:

```powershell
# 1. perkakas dasar
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
# tutup & buka ulang PowerShell setelah ini

# 2. ambil proyek
cd "$HOME\Documents"
git clone https://github.com/Belliond/model-klasifikasi-ann.git
cd model-klasifikasi-ann

# 3. environment + library
uv python install 3.12
uv venv .venv --python 3.12
uv pip install -r requirements-lock.txt --python .venv\Scripts\python.exe

# 4. kernel jupyter
.\.venv\Scripts\python.exe src\fix_kernel.py

# 5. dataset
New-Item -ItemType Directory -Force -Path dataset\extracted\cdc_diabetes, dataset\extracted\dry_bean
Expand-Archive dataset\diabetes.zip -DestinationPath dataset\extracted\cdc_diabetes -Force
Expand-Archive "dataset\dry+bean+dataset.zip" -DestinationPath dataset\extracted\dry_bean -Force

# 6. verifikasi
.\.venv\Scripts\python.exe src\check_env.py
.\.venv\Scripts\python.exe src\smoke_test.py
```

---

## Cara Menjalankan

### 1. Buka terminal di folder proyek

```powershell
cd "$HOME\Documents\model-klasifikasi-ann"
```

> ℹ️ Sesuaikan dengan lokasi hasil `git clone` kamu. Yang penting kamu berada di
> folder yang berisi `README.md` dan `notebooks\`.

### 2. Aktifkan environment

```powershell
& ".\.venv\Scripts\Activate.ps1"
```

Kalau muncul error *"running scripts is disabled on this system"*, jalankan **sekali saja**:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Tanda berhasil: ada tulisan `(.venv)` di depan prompt terminal.

### 3. Jalankan Jupyter

```powershell
jupyter lab
```

> ⚠️ **Penting:** saat membuat notebook baru, pilih kernel **"Python (Tubes AI)"**.
> Jangan pilih `python3` — itu kernel lain dan TensorFlow tidak akan terbaca.

### 4. Export notebook ke PDF

Notebook di-export ke HTML dulu, lalu dicetak ke PDF ukuran A4 oleh Chrome.

```powershell
# 1. notebook -> HTML
jupyter nbconvert --to html --output-dir output\reports --output ModelANN_TubesAI notebooks\ModelANN_TubesAI.ipynb

# 2. HTML -> PDF A4 (butuh Google Chrome terpasang)
python src\build_notebook_pdf.py
```

> ℹ️ `nbconvert --to pdf` langsung tidak dipakai karena hasilnya sering gagal di
> Windows dan ukuran halamannya bukan A4. Skrip `build_notebook_pdf.py` menyuntikkan
> CSS `@page { size: A4 }` sebelum mencetak, sehingga hasilnya konsisten A4.

### 5. Cek kesehatan environment (opsional)

```powershell
python src\check_env.py
```

---

## Penjelasan File

### `src/utils.py` — fungsi bantu

Kumpulan fungsi yang dipakai bersama oleh notebook binary-class dan multi-class,
supaya preprocessing, plotting, dan evaluasi hasilnya konsisten.

**Cara pakai di notebook:**

```python
import sys
sys.path.insert(0, "../src")
import utils
```

#### Konstanta path

| Nama | Isi |
|---|---|
| `utils.ROOT` | Path folder proyek |
| `utils.DATASET_DIR` | `dataset/extracted/` |
| `utils.FIGURES_DIR` | `output/figures/` |
| `utils.MODELS_DIR` | `output/models/` |
| `utils.REPORTS_DIR` | `output/reports/` |
| `utils.DATA_PATHS` | Dict path semua dataset (lihat tabel [Dataset](#dataset)) |
| `utils.PHISHING_DROP_COLS` | Kolom teks phishing yang wajib dibuang |

#### Fungsi visualisasi

| Fungsi | Kegunaan |
|---|---|
| `set_style()` | Set gaya plot seragam (dipanggil sekali di awal notebook) |
| `save_fig(name, fig=None)` | Simpan grafik ke `output/figures/` |
| `plot_class_distribution(y, title, name)` | Bar chart distribusi kelas + jumlah tiap kelas |
| `plot_training_history(history, name)` | Grafik loss & accuracy per epoch (train vs validation) |
| `plot_confusion_matrix(y_true, y_pred, labels, name, normalize)` | Confusion matrix, opsional dinormalisasi |
| `compare_experiments(rows, name)` | Bar chart perbandingan akurasi antar konfigurasi ANN |

#### Fungsi evaluasi

| Fungsi | Kegunaan |
|---|---|
| `evaluate(y_true, y_pred, y_proba, average)` | Hitung accuracy, precision, recall, F1, ROC-AUC → kembalikan dict |
| `print_report(y_true, y_pred, target_names)` | Classification report per kelas (tabel precision/recall/F1) |
| `save_metrics(metrics, name)` | Simpan metrik ke JSON di `output/reports/` |

**Contoh pemakaian lengkap:**

```python
import utils

utils.set_style()

# 1. Lihat distribusi kelas
utils.plot_class_distribution(y, "Distribusi Kelas Diabetes", "dist_diabetes")

# 2. Setelah training
utils.plot_training_history(history, "history_diabetes")

# 3. Evaluasi
y_pred  = (model.predict(X_test) > 0.5).astype(int).ravel()
y_proba = model.predict(X_test).ravel()
metrik  = utils.evaluate(y_test, y_pred, y_proba)

utils.plot_confusion_matrix(y_test, y_pred, name="cm_diabetes")
utils.print_report(y_test, y_pred)
utils.save_metrics(metrik, "metrik_diabetes")
```

### `src/check_env.py` — cek environment

Memverifikasi semua library bisa di-import dan menampilkan versinya.
Gunakan kalau curiga ada library yang rusak.

```powershell
python src\check_env.py
```

### `src/build_readme_pdf.py` — build README ke PDF

Mengubah `README.md` menjadi `README.pdf` (8 halaman, ada daftar isi + nomor halaman).
Script ini otomatis menangani emoji dan karakter kotak yang tidak bisa dirender xelatex.

```powershell
python src\build_readme_pdf.py
```

Jalankan setiap kali `README.md` diubah. Butuh `pandoc` dan `xelatex` — keduanya sudah terpasang.

### `src/build_notebook_pdf.py` — build notebook ke PDF A4

Mengubah `output/reports/ModelANN_TubesAI.html` menjadi PDF berukuran A4
(595 x 842 pt) memakai Chrome headless. Jalankan setelah notebook di-export ke HTML.

```powershell
python src\build_notebook_pdf.py
```

### `src/smoke_test.py` — tes cepat dataset

Memuat CDC Diabetes dan Dry Bean, menampilkan shape, missing value, dan distribusi kelas.
Berguna untuk memastikan dataset terbaca sebelum mulai eksperimen.

```powershell
python src\smoke_test.py
```

### `src/evaluate_extra.py` — evaluasi tambahan

Menghitung PR-AUC, lift, interval kepercayaan bootstrap, metrik per kelas, model
pembanding (regresi logistik, pohon keputusan, gradient boosting), tumpang tindih
duplikat, dan kalibrasi. Memakai model serta scaler yang sudah tersimpan, jadi tidak ada
pelatihan ulang model utama. Hasil ditulis ke `output/reports/metrics_extra.json`.

```powershell
python src\evaluate_extra.py
```

### `src/evaluate_dedup.py` — uji kebocoran duplikat

Membuang seluruh baris duplikat dari dataset binary, melatih ulang model dengan
konfigurasi yang sama, lalu membandingkan hasilnya. Hasil ditulis ke
`output/reports/metrics_dedup.json`.

```powershell
python src\evaluate_dedup.py
```

### `docs/PANDUAN_ENVIRONMENT.md`

Panduan teknis environment: daftar package + versi, catatan GPU, dan troubleshooting.

### `docs/Spesifikasi Tugas Besar (UAS).pdf`

Spesifikasi resmi dari dosen. **Baca ini** untuk aturan pengumpulan.

---

## Dataset

Tugas menyediakan **lima** dataset, tetapi proyek ini **hanya memakai dua**:

| Dataset | Baris | Kolom | Kelas | Tipe | Path (`utils.DATA_PATHS`) | Di repo? |
|---|---|---|---|---|---|---|
| CDC Diabetes | 253.680 | 22 | 2 (86,1% / 13,9%) | Binary | `cdc_diabetes_binary` | ✅ |
| Dry Bean | 13.611 | 17 | 7 (26% s.d. 3,8%) | Multi-class | `dry_bean` | ✅ |
| PhiUSIIL Phishing | 235.795 | 56 | 2 (57% / 43%) | Binary | `phishing_url` | ❌ |
| Students Dropout | 4.424 | 37 | 3 (49,9/32,1/17,9) | Multi-class | `students_dropout` | ❌ |
| Obesity | 2.111 | 17 | 7 (16,6% s.d. 12,9%) | Multi-class | `obesity` | ❌ |

**Kenapa CDC Diabetes + Dry Bean?** Keduanya sudah numerik penuh dan tanpa missing
value, jadi bisa fokus ke eksplorasi arsitektur ANN. Satu mewakili kasus
**binary-class tidak seimbang**, satu mewakili **multi-class dengan kelas minoritas
ekstrem** — dua kondisi yang berbeda dan sama-sama menarik dibahas.

### Berkas dataset di repo

```
dataset/
├── diabetes.zip            6,0 MB  → berisi 3 varian CDC Diabetes
└── dry+bean+dataset.zip    4,5 MB  → berisi Dry Bean (.arff, .txt, .xlsx)
```

Keduanya **arsip asli dari sumber**, sengaja disimpan apa adanya. Ekstrak dengan
perintah di [Langkah 7](#langkah-7--ekstrak-dataset).

### Varian CDC Diabetes yang dipakai

Arsip `diabetes.zip` berisi tiga varian:

| Berkas | Baris | Dipakai? |
|---|---|---|
| `diabetes_binary_health_indicators_BRFSS2015.csv` | 253.680 | ✅ **Ya** |
| `diabetes_binary_5050split_health_indicators_BRFSS2015.csv` | 70.692 | ❌ Tidak |
| `diabetes_012_health_indicators_BRFSS2015.csv` | 253.680 | ❌ Tidak |

Varian `5050split` sengaja **tidak** dipakai karena sudah diseimbangkan paksa menjadi
50:50 — kondisi ketidakseimbangan kelas yang justru menjadi objek kajian jadi hilang.
Varian `diabetes_012` (tiga kelas) juga tidak dipakai karena proyek ini butuh satu
kasus binary-class.

### ⚠️ Jebakan dataset

**CDC Diabetes** imbalance (86% vs 14%). Bahan diskusi yang bagus untuk SMOTE / `class_weight`.

**Dry Bean** punya kelas minoritas ekstrem (BOMBAY hanya 3,8%). Perhatikan F1-score per kelas,
bukan hanya akurasi.

**PhiUSIIL Phishing** (tidak dipakai di proyek ini) punya kolom teks (`FILENAME`, `URL`,
`Domain`, `TLD`, `Title`). Kalau suatu saat dipakai, kolom itu wajib dibuang lewat
`utils.PHISHING_DROP_COLS` — kalau tidak, model bisa "curang" dan akurasi jadi ~100%
tapi tidak bermakna.

---

## Library Inti yang Dipakai

Environment ini berisi **140 paket**, tapi yang benar-benar kamu tulis di notebook
hanya **7 library**. Sisanya (131 paket) adalah dependensi otomatis yang tidak pernah
kamu `import` langsung.

### 7 library yang kamu pakai

| Library | Cara import | Gunanya |
|---|---|---|
| **pandas** | `import pandas as pd` | Baca CSV/Excel, urus tabel data |
| **numpy** | `import numpy as np` | Hitung array & matriks |
| **scikit-learn** | `from sklearn...` | Split data, scaling, encoding, metrik evaluasi |
| **TensorFlow / Keras** | `import tensorflow as tf` | **Bangun & latih ANN-nya** |
| **matplotlib** | `import matplotlib.pyplot as plt` | Bikin grafik |
| **seaborn** | `import seaborn as sns` | Grafik yang lebih cantik |
| **imbalanced-learn** | `from imblearn...` | SMOTE untuk atasi data imbalance |

### Pendukung (bukan untuk koding model)

| Library | Gunanya |
|---|---|
| **openpyxl** | Baca Dry Bean dari `.xlsx` (tidak perlu kalau pakai `.arff`) |
| **nbconvert** | Export notebook `.ipynb` → PDF |

### Kalau disederhanakan lagi

Inti saripatinya sebenarnya **3 library**:

1. **pandas** → memasukkan data
2. **TensorFlow / Keras** → membuat model ANN
3. **scikit-learn** → mengukur hasilnya

Sisanya pelengkap. Kalau kamu paham tiga ini, tugasnya jalan.

### Pembagian 297 item di folder `site-packages`

Kalau kamu buka `.venv/Lib/site-packages`, Explorer menampilkan **297 item**.
Itu bukan 297 library — rinciannya:

| Jenis | Jumlah | Keterangan |
|---|---|---|
| Paket asli (kode) | 141 | folder berisi kode Python |
| Folder `.dist-info` | 140 | metadata paket (nama, versi, lisensi) |
| File lepas | 15 | `.pth`, `.pyd`, dll |
| **Total** | **297** | ← yang dilihat Explorer |

Setiap paket punya **2 folder**: kode + metadata. Contoh `imbalanced_learn-0.14.2.dist-info`
(metadata) dan `imblearn` (kode) adalah **satu paket yang sama**.

Jumlah paket sebenarnya adalah **140**, sesuai output `uv pip list`.

### Kenapa jadi 2 GB?

| Paket | Ukuran | Porsi |
|---|---|---|
| **tensorflow** | **1.404 MB** | **70%** |
| scipy | 94 MB | 5% |
| clang (dependensi TF) | 80 MB | 4% |
| pandas | 45 MB | 2% |
| sklearn | 33 MB | 2% |
| sisanya | ~380 MB | 17% |

TensorFlow sendirian menghabiskan 1.404 MB karena membawa library komputasi numerik
dalam satu paket. Ini normal untuk proyek deep learning.

### Jawaban kalau ditanya penguji

> "Untuk membangun ANN saya pakai **TensorFlow/Keras** karena menyediakan layer Dense,
> fungsi aktivasi, dan optimizer siap pakai. Untuk preprocessing dan evaluasi pakai
> **scikit-learn** — `train_test_split`, `StandardScaler`, dan `classification_report`.
> Data diolah dengan **pandas**, dan visualisasi pakai **matplotlib**."

Yang dinilai bukan panjang daftarnya, tapi apakah kamu tahu **kenapa** pakai tiap library.

---

## Perkakas Terpasang

### Perkakas sistem (di luar Python)

| Kategori | Perkakas | Versi di mesin pengembang | Wajib? |
|---|---|---|---|
| Version control | Git | 2.55.0 | ✅ |
| Package manager Python | uv | 0.13.9 | ✅ |
| Python | CPython | 3.12.10 | ✅ |
| Browser | Google Chrome | — | ⚠️ untuk export PDF |
| Konversi dokumen | Pandoc | 3.14 | ⚠️ untuk build laporan |
| LaTeX | MiKTeX (XeTeX) | 25.12 | ⚠️ untuk build laporan |

Cara memasangnya ada di [Persiapan dari Nol](#persiapan-dari-nol-instalasi).

### Library Python

| Kategori | Package | Versi |
|---|---|---|
| Data | pandas | 3.1.1 |
| Data | numpy | 2.5.5 |
| Data | openpyxl / xlrd | 3.1.5 / 2.0.2 |
| Data | scipy | 1.18.1 |
| ML | scikit-learn | 1.9.1 |
| ML | imbalanced-learn (SMOTE) | 0.14.2 |
| ANN | TensorFlow | 2.21.0 |
| ANN | Keras | 3.15.1 |
| Visualisasi | matplotlib | 3.11.2 |
| Visualisasi | seaborn | 0.13.2 |
| Notebook | jupyterlab | 4.6.6 |
| Notebook | nbconvert | 7.17.2 |
| Pendukung | joblib / tqdm | 1.6.0 / 4.70.1 |

Daftar lengkap 140 paket beserta versinya ada di **`requirements-lock.txt`**.

### Catatan GPU

**GPU tidak tersedia — dan tidak dibutuhkan.**

TensorFlow di Windows native memang CPU-only sejak versi 2.11. Untuk dataset tabular
seperti tugas ini, training MLP di CPU hanya butuh detik sampai beberapa menit.
Tidak perlu install CUDA.

---

## Troubleshooting

### Masalah saat instalasi

| Masalah | Penyebab | Solusi |
|---|---|---|
| `git` / `uv` **tidak dikenali** setelah install | PowerShell lama belum membaca PATH baru | **Tutup PowerShell, buka lagi.** Kalau masih gagal, restart laptop |
| `winget` **tidak dikenali** | Windows 10 lama / Store dihapus | Pasang manual dari situs resmi (lihat Langkah 2) |
| `uv pip install` **gagal di tengah** (koneksi putus) | Unduhan TensorFlow besar | Jalankan ulang perintah yang sama — `uv` melanjutkan dari cache |
| Instalasi **lama sekali / seperti hang** | Mengunduh TensorFlow ±600 MB | Normal. Cek Task Manager, pastikan ada aktivitas jaringan |
| `running scripts is disabled` | Kebijakan eksekusi PowerShell | `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` |
| `No module named pip` | Normal — `.venv` dibuat `uv` tanpa pip | Gunakan `uv pip install ... --python .venv\Scripts\python.exe` |
| `uv venv` bilang **Python tidak ditemukan** | Python 3.12 belum dipasang | `uv python install 3.12` lalu ulangi |
| `Expand-Archive` bilang **file tidak ada** | Salah folder, atau nama file beda | Pastikan `dir` menampilkan `diabetes.zip`. Nama `dry+bean+dataset.zip` mengandung `+`, jadi **pakai tanda kutip** |
| Dataset **tidak ditemukan** saat notebook jalan | `dataset/extracted/` belum dibuat | Ulangi [Langkah 7](#langkah-7--ekstrak-dataset) |

### Masalah saat menjalankan

| Masalah | Solusi |
|---|---|
| `jupyter` tidak dikenali | Environment belum aktif — jalankan `Activate.ps1` |
| Kernel **"Python (Tubes AI)"** tidak muncul | Jalankan `.\.venv\Scripts\python.exe src\fix_kernel.py`, lalu restart Jupyter |
| `ModuleNotFoundError` | Pastikan pakai `.venv\Scripts\python.exe`, bukan `python` global |
| Notebook jalan tapi **sangat lambat** | Wajar di CPU. Dataset CDC Diabetes ±203 ribu baris butuh beberapa menit |
| Angka hasil **beda** dari laporan | Pastikan pakai `requirements-lock.txt` dan tidak mengubah `SEED = 42` |

### Masalah saat build PDF

| Masalah | Solusi |
|---|---|
| Export PDF gagal | Cek `xelatex --version`. Jalankan nbconvert dari folder root proyek |
| Export PDF **menggantung** | MiKTeX menunggu konfirmasi package. Set *install missing packages* ke **Yes** |
| `pandoc` tidak dikenali | Pandoc tidak di PATH — lihat catatan PATH di Langkah 8 |
| PDF notebook bukan A4 | Jangan pakai `nbconvert --to pdf`. Pakai `python src\build_notebook_pdf.py` |
| Library rusak / aneh | `python src\check_env.py` untuk diagnosa |

---

## Aturan Main

1. **Jangan install package ke Python global.** Selalu ke `.venv`.
2. **Jangan hapus `dataset/*.zip`.** Itu arsip cadangan.
3. **Selalu pilih kernel "Python (Tubes AI)"** di Jupyter.
4. **Jalankan perintah dari folder root proyek**, bukan dari dalam `notebooks/`.
5. **Backup sebelum eksperimen besar.** Simpan model ke `output/models/`.
