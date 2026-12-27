# Eksperimen Fine-Tuning IndoBART-v2: Prediksi Abstrak Dokumen Seminar Hasil

Kode eksperimen skripsi Riski Waloyojati (200605110015). Setiap langkah mengikuti Bab III proposal (Revisi 10); nomor subbab acuan dicantumkan di kepala setiap skrip.

## Struktur

| Berkas | Isi | Acuan proposal |
|---|---|---|
| `config.py` | Semua parameter: seed, kuota token, Tabel 3.3, decoding, evaluasi, saklar teks rusak | 3.2.5, 3.3.3, Tabel 3.3, 3.7 |
| `langkah_00_baca_pdf.py` | Membaca identitas dari PDF semhas dan PDF final, termasuk halaman ABSTRAK, lalu mengisi kedua CSV | 3.2.1 |
| `langkah_01_pencocokan.py` | NIM/nama → kemiripan judul → cek manual → versi terakhir → tahun 2022–2026 → abstrak utuh. **Setiap PDF semhas mendapat status akhir** | 3.2.2, 3.2.3 |
| `langkah_02_ekstraksi.py` | PyMuPDF, pembersihan halaman, deteksi BAB I–IV, hapus identitas, segmentasi kalimat | 3.3.2 |
| `langkah_02b_cek_versi.py` | Kemiripan semhas vs final dan keberadaan draf abstrak (deskriptif) | 2.1, 2.1.1 |
| `langkah_03_dataset.py` | Teks sumber 512 token, **deteksi teks rusak**, split 60:20:20, karakteristik dataset, daftar eksklusi | 3.2.4, 3.2.5, 3.3.3, Tabel 3.2 |
| `langkah_04_finetune.py` | Fine-tuning sesuai Tabel 3.3, dengan opsi `--seed` untuk uji pengulangan | 3.5 |
| `langkah_05_prediksi.py` | S0, S1, S2. Hasil disimpan setiap kali satu skenario selesai | 3.6 |
| `langkah_06_evaluasi.py` | ROUGE-1/2/L, BERTScore, U>, U<, U=, serta `RINGKASAN_BAB4.md` | 3.7 |
| `langkah_07_audit.py` | **Audit** data, teks sumber, pelatihan, dan keluaran, ditambah lembar cek manual. Tidak melatih ulang | – |
| `langkah_08_rekap_seed.py` | **Rekap uji pengulangan seed** (opsional) | – |
| `src/rusak.py` | Pendeteksi teks rusak akibat *encoding* font PDF | Tabel 3.2 |
| `src/jejak.py` | Penyusun `daftar_eksklusi.csv` | – |
| `pembentukan_dokumen_semhas.ipynb` | Membentuk dokumen seminar hasil dari PDF skripsi final (dijalankan sebelum langkah 00) | – |
| `diagnosa_bug.py` | Uji pengaruh token `<s>` pada masukan encoder | – |
| `eksperimen_tambahan.py` | Eksperimen tambahan di luar hasil utama (stopword, stemming, 1024 token) | – |
| `eksperimen_final.ipynb` | Menjalankan semua langkah secara berurutan (bagian A–F; Jupyter lokal atau Colab) | – |
| `tests/test_logika.py` | Uji logika tanpa GPU | – |

## Pemasangan (Windows, GPU NVIDIA)

Jalankan di PowerShell dari folder proyek:

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu126   # PyTorch GPU dulu (>= 2.6)
pip install notebook -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # harus True
jupyter notebook
```

Untuk sesi berikutnya, cukup jalankan `cd` ke folder proyek, `Set-ExecutionPolicy ...`, `.\.venv\Scripts\Activate.ps1`, lalu `jupyter notebook`.

Nilai bawaan `config.py` disesuaikan untuk GPU 6 GB (GTX 1660 Ti): `BATCH_PER_STEP=1`, `GRAD_ACCUM=8` (batch efektif tetap 8), dan `BATCH_GENERASI=2`.

## Menyiapkan data (`data/raw/`)

1. `semhas_pdf/`: PDF dokumen seminar hasil.
2. `final_pdf/`: PDF skripsi final.

Langkah 00 membuat `metadata_semhas.csv` dan `etheses.csv`. Periksa `hasil/log_baca_pdf.csv` dan lengkapi CSV bila ada kolom yang kosong. Setelah CSV diedit, jangan jalankan langkah 00 lagi.

## Urutan menjalankan dan titik pemeriksaan manual

| Langkah | Yang Anda periksa/isi |
|---|---|
| 01 | `data/raw/cek_manual.csv`: `terima`/`tolak` untuk pasangan dengan judul berubah |
| 03 | `data/raw/koreksi_teks_rusak.csv`: `rusak`/`bukan_rusak` untuk dokumen yang ditandai teks rusak (lihat bagian di bawah) |
| 07 | `hasil/cek_manual_deteksi_bab.csv`, `hasil/cek_manual_abstrak.csv`, `hasil/cek_manual_pasangan.csv`: isi ya/tidak |

### Teks rusak akibat *encoding* font PDF
Beberapa PDF tampak normal di layar, tetapi teksnya terbaca rusak, misalnya "daltal yalng" untuk "data yang". Langkah 03 mendeteksinya. Aturannya, dokumen dianggap rusak bila:
- (a) teks sumber memuat minimal satu kalimat rusak, atau
- (b) salah satu dari BAB I/III/IV rusak secara keseluruhan, atau
- (c) abstrak final memuat kalimat rusak.

Prosedurnya:
1. Dengan saklar `KELUARKAN_TEKS_RUSAK = False` (bawaan), dokumen hanya **dicatat** di `hasil/log_teks_rusak.csv` dan `data/raw/koreksi_teks_rusak.csv`. Hasil eksperimen tidak berubah.
2. Verifikasi setiap dokumen yang ditandai. Salin teks dari PDF-nya lalu tempel ke Notepad. Isi kolom `keputusan` dengan `rusak` atau `bukan_rusak`.
3. Bila memutuskan mengeluarkan, ubah `KELUARKAN_TEKS_RUSAK = True`, hapus `hasil/prediksi_uji.csv`, lalu jalankan ulang langkah 03 sampai 07. Pembagian data akan diundi ulang dari dokumen yang tersisa (seed tetap 42), sehingga semua skor berubah sedikit.

### Uji pengulangan seed (opsional)
Seed hanya memengaruhi pelatihan S2. Pembagian data tetap memakai `SEED_SPLIT = 42`.

```
python langkah_04_finetune.py --seed 43
python langkah_05_prediksi.py --seed 43
python langkah_06_evaluasi.py --seed 43
(ulangi untuk 44)
python langkah_08_rekap_seed.py
```

Hasil setiap seed tersimpan di `hasil/seed_43/` dan `checkpoint/seed_43/`. Rekapnya ada di `hasil/rekap_seed.md`.

## Memperbarui dari versi kode sebelumnya (hasil BAB IV sudah ada)

1. Salin berkas kode baru ke folder lama dan timpa. **Jangan** hapus `data/`, `hasil/`, `checkpoint/`, dan `.venv/`.
2. Jalankan langkah **01** untuk membuat ulang log berstatus lengkap. `pasangan.csv` tidak berubah.
3. Jalankan langkah **03**. Selama saklar `False`, dataset dan pembagian data **identik** dengan sebelumnya. Langkah ini menambah `log_teks_rusak.csv`, `split_dokumen.csv`, dan `daftar_eksklusi.csv`.
4. Jalankan langkah **07** (audit).
5. Opsional: jalankan langkah **06** untuk membuat ulang `RINGKASAN_BAB4.md` dengan format baru (± 10 menit untuk BERTScore). Angkanya tetap sama.

Tidak perlu melatih ulang. Untuk hasil yang dilatih dengan kode lama, `config_dipakai.py` dan `checkpoint_hash.json` dibuat oleh langkah 07.

## Pemetaan keluaran → BAB IV

| Bagian BAB IV | Berkas di `hasil/` |
|---|---|
| **4.1.1** Alur seleksi (jumlah per tahap) | `seleksi_00_*.json`, `seleksi_01_*.json`, `seleksi_02_*.json`, `seleksi_03_teks_rusak.json` |
| Daftar berkas yang dikeluarkan beserta alasannya | `daftar_eksklusi.csv` |
| Dokumen per tahun & split | `tabel_dokumen_per_tahun.csv`, `split_dokumen.csv` |
| Panjang dokumen, cakupan kata, n-gram baru | `tabel_panjang.csv`, `tabel_cakupan_kata_per_bab.csv`, `tabel_ngram_baru.csv` |
| Perbedaan versi semhas vs final | `ringkasan_perbedaan_versi.json`, `tabel_perbedaan_versi.csv` |
| Teks rusak | `log_teks_rusak.csv`, `seleksi_03_teks_rusak.json` |
| Hasil cek manual deteksi bab | `cek_manual_deteksi_bab.csv` (setelah Anda isi) |
| **4.1.2** Lingkungan, konfigurasi, nilai k | `lingkungan.json`, `tokenizer_cek.json`, `data/processed/statistik_panjang.json` |
| **4.2.1** Pelatihan | `log_pelatihan.csv`, `ringkasan_pelatihan.json`, `gambar_kurva_loss.png`, `gambar_rougeL_validasi.png` |
| **4.2.2–4.2.5** Skor S0/S1/S2 dan U>, U<, U= | `tabel_ringkasan_skor.csv`, `tabel_persentase_dokumen.csv`, `gambar_boxplot_skor.png` |
| **4.3** Pola keluaran dan contoh | `tabel_panjang_keluaran.csv`, `contoh_kualitatif.csv` |
| Kapan S2 kalah dari S1, skor per tahun | `audit_S2_kalah_S1.csv`, `audit_skor_per_tahun.csv` |
| Keterbatasan (audit) | `AUDIT.md`, `audit_per_dokumen.csv` |
| Uji pengulangan seed (bila dijalankan) | `rekap_seed.md`, `rekap_seed.csv` |
| Semua tabel dalam satu berkas | `RINGKASAN_BAB4.md` |

## Keputusan implementasi yang perlu dicatat di BAB III/IV

1. **Format masukan IndoNLG.** k = 3, yaitu `<s>`, `</s>`, dan `[indonesian]`. Alasan penambahan `<s>` diuji pada `diagnosa_bug.py`.
2. **Huruf kecil** diterapkan pada ROUGE dan BERTScore, karena IndoNLG melatih dengan huruf kecil.
3. **Tokenizer** dibaca dari `sentencepiece.bpe.model`, dengan ID token khusus yang sama dengan `IndoNLGTokenizer`. Hasil pengecekannya ada di `tokenizer_cek.json`.
4. **Pengalihan kuota:** kuota BAB I = 512 − k − token BAB IV − token BAB III yang terpakai.
5. **S0:** kalimat yang membuat jumlah kata mencapai median tetap diikutkan.
6. **U=** dihitung langsung dari skor yang dibulatkan 4 desimal.
7. **Ambang:** kemiripan judul < 0,50 → cek manual; < 200 karakter/halaman → hasil pindai; bab < 50 kata → tidak lengkap; abstrak < 50 kata atau bukan bahasa Indonesia → dikeluarkan.
8. **Batas mBERT 512 wordpiece:** jumlah acuan dan prediksi yang melebihinya dicatat di `info_bertscore.json`.
9. **Deteksi bab** mengutamakan judul `BAB` di awal halaman, mengenali "BAB 1" maupun "BAB I", dan membuang baris kode program.
10. **Aksara Arab** tidak dihapus. Jumlahnya dilaporkan oleh audit.
11. **Teks rusak:** aturan dan ambangnya ada di `config.py`. Deteksinya heuristik dan diverifikasi manual. Bila dokumen dikeluarkan, tambahkan aturannya di Subbab 3.3.2.
12. **Seed:** `SEED_SPLIT = 42` untuk pembagian data dan `SEED_LATIH = 42` untuk pelatihan. Uji pengulangan memakai seed 43, 44, 45 dan 46 (total 5 run bersama seed 42). Bila dijalankan, tambahkan satu kalimat di Subbab 3.5.

> Data mentah, teks skripsi, dan checkpoint **tidak disertakan** di repositori ini. Folder `hasil/` hanya memuat tabel agregat dan grafik.
>
> `data/`, `hasil/log_*.csv`, `hasil/daftar_eksklusi.csv`, dan `hasil/cek_manual_*.csv` memuat nama/NIM. Jangan dibagikan atau dilampirkan.
