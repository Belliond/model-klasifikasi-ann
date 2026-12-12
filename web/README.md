# Situs Presentasi — Dimar Famiglia

Dek presentasi berbasis web (25 slide, 16:9) untuk Tugas Besar Inteligensi Buatan.
Tema gelap navy + cyan, semua angka diambil dari model yang benar-benar dilatih.
Setiap slide punya **catatan narasi** untuk pembicara.

Versi online: **https://belliond.github.io/model-klasifikasi-ann/** (GitHub Pages, dari branch `gh-pages`).

## Cara menjalankan

**Cara paling cepat:** klik dua kali `index.html`. Situs berjalan tanpa server dan tanpa internet
(font dan gambar sudah ada di dalam folder ini).

**Untuk merekam video** (disarankan, layar penuh tanpa bilah browser):

```powershell
# dari folder root proyek
python -m http.server 8000 --directory web
# lalu buka http://localhost:8000 di Chrome, tekan F untuk layar penuh
```

## Kontrol

| Tombol | Fungsi |
|---|---|
| `→` `↓` `Spasi` `Enter` `PageDown` | slide berikutnya |
| `←` `↑` `PageUp` | slide sebelumnya |
| `Home` / `End` | slide pertama / terakhir |
| `N` | buka/tutup **catatan narasi** pembicara |
| `C` | buka/tutup **area wajah** (strip kosong di kanan untuk kamera) |
| `F` | layar penuh |
| `O` | ringkasan semua slide (klik untuk melompat) |
| `Esc` | tutup catatan / ringkasan |
| Geser / roda tetikus | pindah slide |

Alamat `index.html#s7` langsung membuka slide 7 — berguna untuk merekam ulang satu bagian saja.
Tambahkan `?notes=1` (mis. `index.html?notes=1#s7`) untuk membuka panel catatan langsung —
praktis saat latihan atau merekam narasi. Tambahkan `?face=1` untuk langsung membuka area wajah.

## Merekam dengan area wajah

Tekan `C` (atau buka `?face=1`). Sayap kanan layar dikosongkan dan diberi kotak garis putus-putus
bertanda **AREA WAJAH** berukuran 16:9. Slide otomatis mengecil dan bergeser ke kiri, jadi isi
slide tidak pernah tertutup. Panel catatan juga berhenti sebelum strip itu, sehingga wajah tetap
terlihat saat membaca narasi.

Dua cara memakai area itu:

1. **OBS / perekam layar** — tambahkan sumber *Video Capture Device*, letakkan menutupi kotak
   AREA WAJAH, lalu rekam seluruh layar. Hasil rekaman sudah berisi slide + wajah, tanpa editing.
2. **Editing terpisah** — rekam slide dan kamera sendiri-sendiri, lalu tempel rekaman kamera
   di atas kotak itu saat menyunting.

Strip hanya muncul di layar lebar (≥ 1100 px); lebarnya 22% layar. Di layar sempit tombol `C`
tidak berefek agar tata letak tidak rusak, dan strip tidak ikut tercetak ke PDF.

## Struktur slide

| Slide | Isi | Komponen video |
|---|---|---|
| 1–2 | Sampul, peta presentasi | Pembuka |
| 3–8 | Bab 1: latar belakang, dua dataset, kualitas data, praproses | (a) Pendahuluan |
| 9–13 | Bab 2: MLP, aktivasi & loss, Adam/dropout/early stopping, metrik | (b) Landasan Teori |
| 14–23 | Bab 3: konfigurasi, prosedur latihan, hasil, class weight, PR-AUC, model pembanding, threshold, simulasi | (c) Simulasi & Hasil |
| 24–25 | Bab 4: kesimpulan dan pembandingan kedua dataset | (d) Kesimpulan |

## Berkas

| Berkas | Keterangan |
|---|---|
| `index.html` | seluruh isi slide |
| `assets/style.css` | tema dan tata letak |
| `assets/app.js` | navigasi, ringkasan, catatan narasi, skala panggung |
| `assets/fonts/fonts.css` | font Exo & Roboto Mono (tertanam, tanpa internet) |
| `assets/img/` | grafik hasil eksperimen + latar dan ilustrasi |

## Catatan teknis

- Panggung dikunci 1600×900 lalu diskalakan otomatis, jadi tata letak tidak pernah bergeser
  di layar atau proyektor apa pun.
- `index.html?static=1` mematikan animasi masuk — dipakai saat mengekspor PDF.
- Catatan narasi disimpan sebagai atribut `data-notes` / `data-dur` di tiap `<section class="slide">`,
  jadi tidak ada berkas terpisah dan tidak ikut tercetak ke PDF.
- PDF cadangan: `../deliverables/DimarFamiglia_124140020_124140152_124140200_124140212_Presentasi_Web.pdf`
  (25 halaman, satu slide per halaman). Bisa dipakai kalau proyektor bermasalah.
- Menghormati `prefers-reduced-motion`.
- Di ponsel: posisi tegak menampilkan petunjuk "putar perangkat" karena format 16:9 tidak
  terbaca di layar sempit; posisi mendatar menampilkan dek dengan bilah kontrol dikecilkan
  dan petunjuk papan ketik disembunyikan. Untuk merekam video, tetap pakai laptop.
