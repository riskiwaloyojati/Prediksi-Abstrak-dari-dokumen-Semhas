"""
Deteksi teks rusak akibat encoding font PDF (kriteria eksklusi Tabel 3.2).

Gejala: PDF tampak normal di layar, tetapi tabel pemetaan huruf di dalam berkas salah,
sehingga teks hasil ekstraksi berbunyi mis. "Pengumpulaln daltal yalng digunalkaln".
Dua tanda yang dipakai:
  1. kata umum bahasa Indonesia (yang, dan, data, sistem, ...) hampir hilang;
  2. kata "langka" (hanya muncul di 1 dokumen dalam korpus) menumpuk.
Pemeriksaan bersifat heuristik -> hasilnya diverifikasi manual (koreksi_teks_rusak.csv).
"""
from __future__ import annotations

import re
from collections import Counter

import config as C

KATA_UMUM = {"yang", "dan", "di", "dengan", "untuk", "dalam", "pada", "ini", "dari", "adalah", "atau",
             "akan", "data", "sistem", "dapat", "tersebut", "sebagai", "oleh", "penelitian",
             "digunakan", "hasil", "metode"}


def kata(t: str) -> list[str]:
    return re.findall(r"[a-z]+", str(t).lower())


def frekuensi_dokumen(teks_per_dokumen: list[str]) -> Counter:
    """Jumlah dokumen yang memuat setiap kata (dasar penentuan kata langka)."""
    df = Counter()
    for t in teks_per_dokumen:
        df.update(set(kata(t)))
    return df


def ukur(teks: str, df_kata: Counter) -> tuple[float, float]:
    """(% kata umum, % kata langka). NaN bila teks < 30 kata."""
    k = kata(teks)
    if len(k) < 30:
        return float("nan"), float("nan")
    umum = sum(w in KATA_UMUM for w in k) / len(k) * 100
    langka = sum(df_kata[w] <= C.RUSAK_DF_KATA_LANGKA for w in k) / len(k) * 100
    return round(umum, 1), round(langka, 1)


def bab_rusak(teks: str, df_kata: Counter) -> bool:
    umum, langka = ukur(teks, df_kata)
    return umum == umum and (umum < C.RUSAK_BAB_MAKS_KATA_UMUM or langka > C.RUSAK_BAB_MIN_KATA_LANGKA)


def kalimat_rusak(kalimat: str, df_kata: Counter) -> bool:
    k = kata(kalimat)
    if len(k) < C.RUSAK_KAL_MIN_KATA:
        return False
    umum = sum(w in KATA_UMUM for w in k) / len(k) * 100
    langka = sum(df_kata[w] <= C.RUSAK_DF_KATA_LANGKA for w in k) / len(k) * 100
    # Catatan: syarat lama "umum == 0" dihapus. Pada data asli syarat itu menandai 50 kalimat normal
    # (kalimat pendek, nama tempat, tabel, istilah asing). Kalimat rusak sungguhan memuat >= 80% kata langka,
    # sedangkan kalimat normal paling tinggi 37,5%.
    return umum < C.RUSAK_KAL_MAKS_KATA_UMUM and langka >= C.RUSAK_KAL_MIN_KATA_LANGKA


def periksa_dokumen(r: dict, df_kata: Counter, segmentasi) -> dict:
    """r: satu rekaman dataset (teks_bab1/3/4, kalimat_bab1/3/4 teks sumber, abstrak)."""
    h = {}
    for b in ("bab1", "bab3", "bab4"):
        u, l = ukur(r[f"teks_{b}"], df_kata)
        h[f"{b}_%kata_umum"], h[f"{b}_%kata_langka"] = u, l
        h[f"{b}_rusak"] = bab_rusak(r[f"teks_{b}"], df_kata)
    kal_ts = list(r["kalimat_bab1"]) + list(r["kalimat_bab3"]) + list(r["kalimat_bab4"])
    kr = [s for s in kal_ts if kalimat_rusak(s, df_kata)]
    ka = [s for s in segmentasi(r["abstrak"]) if kalimat_rusak(s, df_kata)]
    h["teks_sumber_kalimat_rusak"] = len(kr)
    h["abstrak_kalimat_rusak"] = len(ka)
    h["contoh"] = (kr or ka or [""])[0][:200]
    h["rusak_otomatis"] = bool(h["bab1_rusak"] or h["bab3_rusak"] or h["bab4_rusak"] or kr or ka)
    return h
