"""
Uji logika pipeline tanpa GPU/model (tokenizer tiruan berbasis spasi).
Jalankan dari folder proyek:  python -m tests.test_logika
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from src import teks as T  # noqa: E402
from src.metrik import persentase_unggul, proporsi_kata_muncul, proporsi_ngram_baru  # noqa: E402
from src.teks_sumber import bentuk_teks_sumber, section_based_lead  # noqa: E402


class TokTiruan:
    """1 kata = 1 token; k = 2 (</s> + [indonesian]) seperti format IndoNLG."""
    k = 2
    def jumlah_token(self, s): return len(s.split())
    def potong(self, s, n): return " ".join(s.split()[:n])


def kal(prefix, n, panjang=10):
    return [f"{prefix}{i} " + " ".join(["kata"] * (panjang - 2)) + " akhir." for i in range(n)]


def test_tanda_hubung():
    assert T.gabung_tanda_hubung("pemro-\nsesan teks") == "pemrosesan teks"
    assert T.gabung_tanda_hubung("masing-\nmasing bab") == "masing-masing bab"


def test_segmentasi():
    s = ("Penelitian ini mengacu pada Lewis et al. (2020) dan Cahyawijaya dkk. untuk model. "
         "Akurasi mencapai 0,95 pada Tabel 3.1 dan seterusnya, dll. Hasilnya baik! Model diuji lagi.")
    k = T.segmentasi_kalimat(s)
    assert len(k) == 4, k
    assert k[0].endswith("untuk model.")


def test_bersihkan_halaman_dan_bab():
    header = "Universitas Islam Negeri Maulana Malik Ibrahim Malang"
    hal = []
    hal.append(f"{header}\nDAFTAR ISI\nBAB I PENDAHULUAN ........ 1\nBAB II STUDI PUSTAKA ...... 9\n"
               "BAB III METODE PENELITIAN ..... 20\nBAB IV HASIL DAN PEMBAHASAN ..... 30\nii")
    hal.append(f"{header}\nABSTRAK\nIni draf abstrak yang tidak boleh ikut.\niii")
    hal.append(f"{header}\nBAB I\nPENDAHULUAN\n1.1 Latar Belakang\nKalimat pendahuluan pertama ada di sini. "
               "Kalimat kedua menjelaskan masalah.\n1")
    hal.append(f"{header}\nBAB II\nSTUDI PUSTAKA\nTeori transformer dijelaskan di sini.\n9")
    hal.append(f"{header}\nBAB III\nMETODE PENELITIAN\nGambar 3.1 Diagram alir penelitian\n"
               "Metode yang digunakan adalah fine-tuning model.\n20")
    hal.append(f"{header}\nBAB IV\nHASIL DAN PEMBAHASAN\nHasil ROUGE-L sebesar 35,2 pada data uji.\n30")
    hal.append(f"{header}\nBAB V\nPENUTUP\nKesimpulan penelitian.\nDAFTAR PUSTAKA\nLewis, M. (2020).\n40")
    bersih = "\n".join(T.bersihkan_halaman(hal))
    assert header not in bersih
    assert "Gambar 3.1" not in bersih
    b = T.deteksi_bab(bersih)
    assert not b["catatan"], b["catatan"]
    assert b["bab1"].startswith("Kalimat pendahuluan pertama"), b["bab1"]
    assert "draf abstrak" not in b["bab1"] + b["bab3"] + b["bab4"]
    assert b["bab3"] == "Metode yang digunakan adalah fine-tuning model."
    assert b["bab4"] == "Hasil ROUGE-L sebesar 35,2 pada data uji."
    assert "Kesimpulan" not in b["bab4"]


def test_bab_hilang():
    b = T.deteksi_bab("BAB I\nPENDAHULUAN\nIsi.\nBAB II\nTEORI\nIsi.")
    assert any("III" in c for c in b["catatan"])


def test_abstrak():
    mentah = ("ABSTRAK\nWaloyojati, Riski. 2026. Implementasi Fine-Tuning IndoBART-v2. Skripsi. "
              "Program Studi Teknik Informatika. Pembimbing: (I) Dr. A (II) Dr. B\n"
              "Penelitian ini memprediksi abstrak dari dokumen seminar hasil. Riski Waloyojati menulis.\n"
              "Kata kunci: IndoBART, peringkasan\nABSTRACT\nThis research ...")
    a = T.bersihkan_abstrak(mentah, ["Riski Waloyojati"])
    assert a.startswith("Penelitian ini memprediksi"), a
    assert "Kata kunci" not in a and "ABSTRACT" not in a and "Riski" not in a



def test_abstrak_kata_kunci_terbungkus_dan_nomor_halaman():
    # kata kunci terbungkus 2 baris + nama pembimbing terbungkus + nomor halaman di akhir
    mentah = ("Halmahera, Shafira. 2025. Peringkasan Teks. Skripsi. Program Studi Teknik Informatika\n"
              "Malang. Pembimbing: (I) Prof. Dr. Contoh Pembimbing, M.T (II) Dr. Budi\n"
              "Crysdian, M.CS.\n"
              "Kata Kunci: Klasifikasi, Kerusakan Bangunan, Pasca Bencana Alam, Support Vector\n"
              "Machine.\n"
              "Dampak dari bencana alam dapat membawa risiko besar terhadap kehidupan, dan\n"
              "kerusakan pada sektor bangunan adalah salah satu kerugian paling fatal.\n13.")
    a = T.bersihkan_abstrak(mentah, ["Shafira Halmahera"])
    assert a.startswith("Dampak dari bencana alam"), a
    assert a.endswith("paling fatal."), a
    assert "Crysdian" not in a and "Machine" not in a
    # baris pertama isi yang pendek TIDAK boleh ikut terbuang
    mentah2 = ("Nama, A. 2023. Judul. Skripsi. Malang. Pembimbing: (I) X, M.Kom (II) Y, M.Kom\n"
               "Kata Kunci: McCall, Pengujian, Sistem Informasi Akademik\n"
               "Sistem Informasi Akademik merupakan bagian dari pengembangan\n"
               "perangkat lunak untuk melakukan managemen data akademik pada pondok pesantren.")
    assert T.bersihkan_abstrak(mentah2).startswith("Sistem Informasi Akademik merupakan")
    # kata kunci terbungkus tanpa titik, disusul isi
    mentah3 = ("Nama, B. 2024. Judul. Skripsi. Malang. Pembimbing: (I) X (II) Y\n"
               "Kata Kunci: Wisata, Kabupaten Bojonegoro, Personal Extreme Programming, Mapping,\n"
               "Rancang Bangun\n"
               "Penelitian ini bertujuan untuk merancang dan membuat sebuah aplikasi berbasis\n"
               "pemetaan yang bertujuan untuk memperkenalkan destinasi wisata.")
    assert T.bersihkan_abstrak(mentah3).startswith("Penelitian ini bertujuan"), T.bersihkan_abstrak(mentah3)


def test_identitas():
    t = T.hapus_identitas("Disusun oleh Riski Waloyojati (200605110015) dibimbing Dr. Fulan.",
                          ["riski waloyojati", "200605110015", "Dr. Fulan"])
    assert "Riski" not in t and "200605110015" not in t and "Fulan" not in t


def test_kuota_teks_sumber():
    tok = TokTiruan()
    b1, b3, b4 = kal("satu", 30), kal("tiga", 5), kal("empat", 40)  # BAB III pendek (50 token)
    h = bentuk_teks_sumber(b1, b3, b4, tok)
    assert h["token_bab4"] == 250                       # 25 kalimat × 10, kalimat ke-26 melebihi 256
    assert h["token_bab3"] == 50 and h["habis_bab3"]     # seluruh BAB III masuk
    assert h["kuota_bab1"] == 512 - 2 - 250 - 50         # sisa kuota dialihkan ke BAB I
    assert h["token_total"] <= 510
    t = h["teks_sumber"]
    assert t.index("satu0") < t.index("tiga0") < t.index("empat0")   # urutan BAB I, III, IV


def test_kalimat_pertama_dipotong():
    tok = TokTiruan()
    h = bentuk_teks_sumber(kal("satu", 5), [" ".join(["x"] * 300)], kal("empat", 5), tok)
    assert h["dipotong_bab3"] and h["token_bab3"] == 128


def test_section_based_lead():
    s = section_based_lead(kal("a", 5), kal("b", 5), kal("c", 5), median_kata=45)
    # bergiliran a0,b0,c0,a1,b1 -> 50 kata >= 45; disusun ulang per bab
    assert s.split()[0] == "a0" and "a1" in s and "b1" in s and "c1" not in s
    assert s.index("a1") < s.index("b0") < s.index("c0")


def test_persentase_unggul():
    u = persentase_unggul(pd.Series([10, 20, 30, 40.00001]), pd.Series([5, 25, 30, 40]))
    assert u["U>"] == 25 and u["U<"] == 25 and u["U="] == 50


def test_ngram_dan_cakupan():
    assert proporsi_ngram_baru("a b c d", "a b x d", 1) == 25
    assert proporsi_ngram_baru("a b c", "a b c", 2) == 0
    assert proporsi_kata_muncul("model indobart baik", "model indobart") == 2 / 3 * 100


def test_split_stratifikasi():
    sys.modules.pop("langkah_03_dataset", None)
    import importlib
    L3 = importlib.import_module("langkah_03_dataset")
    df = pd.DataFrame({"tahun": np.repeat(C.TAHUN_VALID, 60)})
    split, cara = L3.bagi_data(df)
    vc = split.value_counts()
    assert (vc["latih"], vc["validasi"], vc["uji"]) == (180, 60, 60), vc
    assert cara == "stratifikasi tahun"
    assert pd.crosstab(df["tahun"], split)["uji"].eq(12).all()


SAMPUL = ("HALAMAN JUDUL\nIMPLEMENTASI FINE-TUNING INDOBART-V2 UNTUK\nPREDIKSI ABSTRAK DARI DOKUMEN\n"
          "SKRIPSI\nOleh :\nRISKI WALOYOJATI\nNIM. 200605110015\nPROGRAM STUDI TEKNIK INFORMATIKA\n"
          "FAKULTAS SAINS DAN TEKNOLOGI\nUNIVERSITAS ISLAM NEGERI MAULANA MALIK IBRAHIM\nMALANG\n2026")
PERSETUJUAN = ("HALAMAN PERSETUJUAN\nTelah diperiksa dan disetujui pada 1 Juni 2026\nPembimbing I,\n"
               "Dr. Fulan Bin Fulan, M.Kom\nNIP. 19800101 200501 1 001\nPembimbing II,\n"
               "Fulanah, M.T\nNIP. 19850101 201001 2 002")
DAFTAR_ISI = "DAFTAR ISI\nABSTRAK .............. xiv\nABSTRACT ........ xv\nBAB I ...... 1"
HAL_ABSTRAK = ("ABSTRAK\nWaloyojati, Riski. 2026. Implementasi Fine-Tuning IndoBART-v2. Skripsi. Program Studi "
               "Teknik Informatika. Pembimbing: (I) Dr. Fulan Bin Fulan,\nM.Kom (II) Fulanah, M.T\n"
               "Penelitian ini memprediksi abstrak dari dokumen\nseminar hasil menggunakan IndoBART-v2.\nxiv")
HAL_ABSTRAK2 = "Hasil menunjukkan ROUGE-L meningkat.\nKata kunci: IndoBART, peringkasan\nxv"
HAL_ABSTRACT = "ABSTRACT\nThis research predicts abstracts.\nxvi"


def test_sampul_dan_abstrak_pdf():
    from src.sampul import ambil_abstrak, baca_sampul, nama_bertanda_nip
    hal = [SAMPUL, PERSETUJUAN, DAFTAR_ISI, HAL_ABSTRAK, HAL_ABSTRAK2, HAL_ABSTRACT]
    s = baca_sampul(hal)
    assert s["nim"] == "200605110015" and s["nama"] == "Riski Waloyojati", s
    assert s["judul"] == "IMPLEMENTASI FINE-TUNING INDOBART-V2 UNTUK PREDIKSI ABSTRAK DARI DOKUMEN", s
    assert s["tahun_sampul"] == "2026"
    assert nama_bertanda_nip(hal) == ["Dr. Fulan Bin Fulan, M.Kom", "Fulanah, M.T"]
    a = ambil_abstrak(hal)
    assert "This research" not in a and "xiv" not in a.split("\n") and "ROUGE-L meningkat" in a, a
    bersih = T.bersihkan_abstrak(a, ["Riski Waloyojati", "Dr. Fulan Bin Fulan, M.Kom", "Fulanah, M.T"])
    assert bersih == ("Penelitian ini memprediksi abstrak dari dokumen seminar hasil menggunakan "
                      "IndoBART-v2. Hasil menunjukkan ROUGE-L meningkat."), bersih


def test_format_asli_uin_2022():
    """Kasus dari PDF asli: 'BAB 1' angka Arab, Sistematika Penulisan, nomor subbab di baris sendiri,
    Kata Kunci di atas isi abstrak, NIM 8 digit, sitasi berinisial."""
    from src.sampul import baca_sampul, pembimbing_dari_abstrak
    hal = [
        "DAFTAR ISI\nBAB 1 PENDAHULUAN ........ 1\nBAB 2 TINJAUAN PUSTAKA ....... 7\nBAB 3 METODOLOGI ..... 22\n"
        "BAB 4 HASIL DAN PEMBAHASAN ..... 31\nDAFTAR PUSTAKA ...... 49",
        "BAB 1\nPENDAHULUAN\n1.1\nLatar belakang\nKalimat latar pertama (S. Anam, 2020) dikutip. Kalimat kedua.\n"
        "1.6 Sistematika Penulisan\nPenulisan dibagi lima bab:\nBAB II\nSTUDI PUSTAKA\nMembahas teori.\nBAB III\n"
        "DESAIN DAN IMPLEMENTASI\nMembahas desain.\nBAB IV\nUJI COBA DAN PEMBAHASAN\nMembahas uji coba.\nBAB V\n"
        "KESIMPULAN\nMembahas kesimpulan.",
        "BAB 2\nTINJAUAN PUSTAKA\n2.1\nPenelitian terkait\nIsi teori sebenarnya.",
        "BAB 3\nMETODOLOGI PENELITIAN\nMetode sebenarnya dijelaskan.\necho $GLOBALS['result'];\n}",
        "BAB 4\nHASIL DAN PEMBAHASAN\nHasil sebenarnya 92 %.",
        "DAFTAR PUSTAKA\nAnam, S. (2020).",
    ]
    b = T.deteksi_bab(hal)
    assert not b["catatan"], b["catatan"]
    assert b["bab1"].startswith("Kalimat latar pertama") and "Membahas kesimpulan." in b["bab1"], b["bab1"]
    assert b["bab2"] == "Isi teori sebenarnya."
    assert b["bab3"] == "Metode sebenarnya dijelaskan.", b["bab3"]
    assert b["bab4"] == "Hasil sebenarnya 92 %."
    k = T.segmentasi_kalimat(b["bab1"])
    assert k[:2] == ["Kalimat latar pertama (S. Anam, 2020) dikutip.", "Kalimat kedua."], k

    s = baca_sampul(["JUDUL A\nHALAMAN JUDUL\nSEMINAR HASIL SKRIPSI\nOleh:\nMAHASISWA CONTOH SATU\nNIM. 12345678\nMALANG\n2022"])
    assert (s["nim"], s["nama"], s["judul"], s["tahun_sampul"]) == ("12345678", "Mahasiswa Contoh Satu", "JUDUL A", "2022"), s

    abs_ = ("Satu, Mahasiswa Contoh. 2022. Sistem Pakar. Skripsi. Jurusan Teknik Informatika. Pembimbing: (I) "
            "Dr. Siti Contohwati, S.Si, M.Kom (II) Hana\nContohsari, M.T.\nKata Kunci : Haid, Istihadah\n"
            "Hukum darah kewanitaan merupakan pembahasan yang rumit. Hasilnya 92 % akurat.")
    assert pembimbing_dari_abstrak(abs_) == ["Dr. Siti Contohwati, S.Si, M.Kom", "Hana Contohsari, M.T"]
    assert T.bersihkan_abstrak(abs_) == "Hukum darah kewanitaan merupakan pembahasan yang rumit. Hasilnya 92 % akurat."
    assert "Siti" not in T.hapus_identitas("Dibimbing Siti Contohwati.", ["Dr. Siti Contohwati, S.Si, M.Kom"])


def test_deteksi_teks_rusak():
    from src.rusak import bab_rusak, frekuensi_dokumen, kalimat_rusak, periksa_dokumen
    normal = ("Penelitian ini menggunakan data yang diperoleh dari sistem dengan metode yang dapat digunakan "
              "untuk klasifikasi pada dokumen dalam aplikasi. Hasil pengujian menunjukkan bahwa sistem tersebut baik. ")
    rusak = ("Pengumpulaln daltal yalng digunalkaln peneliti aldal alh kebutuhaln dal alm medial lalrval. "
             "Aldalpun daltal yalng dialmbil aldal dual daltal yalitu daltal primer sertal sekunder kal ibralsi. ")
    korpus = [normal * 5 + f" unik{i}" for i in range(6)] + [rusak * 5]
    df = frekuensi_dokumen(korpus)
    assert kalimat_rusak(rusak.split(". ")[0] + ".", df)
    assert not kalimat_rusak(normal.split(". ")[0] + ".", df)
    assert bab_rusak(rusak * 5, df) and not bab_rusak(normal * 5, df)
    r = {"teks_bab1": normal * 5, "teks_bab3": rusak * 5, "teks_bab4": normal * 5,
         "kalimat_bab1": [normal], "kalimat_bab3": [rusak.split(". ")[0] + "."], "kalimat_bab4": [normal],
         "abstrak": normal}
    h = periksa_dokumen(r, df, T.segmentasi_kalimat)
    assert h["rusak_otomatis"] and h["bab3_rusak"] and h["teks_sumber_kalimat_rusak"] == 1
    r_ok = {**r, "teks_bab3": normal * 5, "kalimat_bab3": [normal]}
    assert not periksa_dokumen(r_ok, df, T.segmentasi_kalimat)["rusak_otomatis"]


def test_dir_seed():
    ck, out = C.dir_seed(C.SEED_LATIH)
    assert (ck, out) == (C.CKPT_DIR, C.OUT_DIR)
    ck, out = C.dir_seed(43)
    assert out.name == "seed_43" and ck.name == "seed_43"
    assert C.BATCH_PER_STEP * C.GRAD_ACCUM == 8




def test_format_token_dengan_bos():
    """Perbaikan bug kata pertama: <s> di awal encoder dan target (diagnosa_bug.py)."""
    from src.tokenizer_indobart import IndoBARTTokenizer
    t = IndoBARTTokenizer.__new__(IndoBARTTokenizer)
    t.bos_id, t.eos_id, t.pad_id, t.lang_id = 0, 2, 1, 40002
    assert t.ids_encoder([10, 11]) == [0, 10, 11, 2, 40002]
    assert t.k == 3
    assert len(t.ids_encoder(list(range(5, 600)))) == 512          # tetap <= 512 termasuk token khusus
    dec, lab = t.ids_decoder_dan_label([10, 11], 341)
    assert dec == [40002, 0, 10, 11, 2] and lab == [0, 10, 11, 2, 40002]
    assert t.awal_decoder == [40002, 0]


def test_ukuran_kelompok_akumulasi():
    from src.model import ukuran_kelompok
    assert [ukuran_kelompok(i, 180, 8) for i in (1, 8, 9, 176)] == [8, 8, 8, 8]
    assert [ukuran_kelompok(i, 180, 8) for i in (177, 180)] == [4, 4]


def test_saring_kalimat_sampah():
    from src.teks_sumber import kalimat_layak
    assert not kalimat_layak("3.2.1 Pengumpulan Data.")
    assert not kalimat_layak("Jumlah Siswa 2.")
    assert not kalimat_layak("Alamat lengkap pendaftar sesuai KTP .................")
    assert kalimat_layak("Penelitian ini menggunakan data dari 2.500 artikel berita.")
    assert kalimat_layak("Versi 3.2 dari pustaka tersebut digunakan pada penelitian ini.")



def test_pangkas_ke_target_300():
    sys.modules.pop("langkah_03_dataset", None)
    import importlib
    L3 = importlib.import_module("langkah_03_dataset")
    df = pd.DataFrame({"doc_id": [f"d{i:03d}" for i in range(301)], "tahun": np.resize(C.TAHUN_VALID, 301)})
    sisa, catat = L3.pangkas_ke_target(df, 300)
    assert len(sisa) == 300 and len(catat) == 1
    split, _ = L3.bagi_data(sisa)
    vc = split.value_counts()
    assert (vc["latih"], vc["validasi"], vc["uji"]) == (180, 60, 60), vc

if __name__ == "__main__":
    lulus = 0
    for nama, f in list(globals().items()):
        if nama.startswith("test_"):
            f(); lulus += 1; print("OK ", nama)
    print(f"\n{lulus} tes lulus")
