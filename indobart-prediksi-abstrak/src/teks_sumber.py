"""
Pembentukan teks sumber (Subbab 3.3.3) dan baseline S0 section-based lead (Subbab 3.6).
"""
from __future__ import annotations

import re

import config as C

_RE_NOMOR_SUBBAB = re.compile(r"^\s*\d+(\.\d+)+\.?\s")   # "3.2.1 Pengumpulan Data."
_RE_TITIK_ISIAN = re.compile(r"\.{5,}")                       # "Alamat ........"
MIN_KATA_KALIMAT = 4


def kalimat_layak(s: str) -> bool:
    """Buang sisa ekstraksi yang bukan kalimat: judul subbab bernomor, baris tabel/formulir
    pendek (< 4 kata, mis. "Jumlah Siswa 2."), dan baris isian bertitik-titik."""
    if len(s.split()) < MIN_KATA_KALIMAT:
        return False
    if _RE_NOMOR_SUBBAB.match(s) or _RE_TITIK_ISIAN.search(s):
        return False
    return True


def saring_kalimat(kalimat: list[str]) -> list[str]:
    return [s for s in kalimat if kalimat_layak(s)]


def _ambil_berurutan(kalimat: list[str], kuota: int, tok) -> tuple[list[str], int, bool]:
    """Ambil kalimat dari awal selama total token <= kuota.
    Jika kalimat pertama sudah melebihi kuota, kalimat itu dipotong pada batas token."""
    pilih, terpakai, dipotong = [], 0, False
    for i, s in enumerate(kalimat):
        n = tok.jumlah_token(s)
        if terpakai + n <= kuota:
            pilih.append(s)
            terpakai += n
            continue
        if i == 0 and kuota > 0:  # pengecualian: kalimat pertama terlalu panjang
            potongan = tok.potong(s, kuota)
            pilih.append(potongan)
            terpakai = tok.jumlah_token(potongan)
            dipotong = True
        break
    return pilih, terpakai, dipotong


def bentuk_teks_sumber(bab1: list[str], bab3: list[str], bab4: list[str], tok) -> dict:
    """Kuota: BAB IV <= 256, BAB III <= 128, BAB I = 512 - k - terpakai(IV) - terpakai(III).

    Sisa kuota BAB IV/III yang tidak terpakai otomatis dialihkan ke BAB I.
    Urutan gabungan: BAB I, BAB III, BAB IV.
    """
    bab1, bab3, bab4 = saring_kalimat(bab1), saring_kalimat(bab3), saring_kalimat(bab4)
    batas = C.MAX_SOURCE_LEN - tok.k
    s4, t4, p4 = _ambil_berurutan(bab4, C.KUOTA_BAB4, tok)
    s3, t3, p3 = _ambil_berurutan(bab3, C.KUOTA_BAB3, tok)
    kuota1 = batas - t4 - t3
    s1, t1, p1 = _ambil_berurutan(bab1, kuota1, tok)

    teks = " ".join(s1 + s3 + s4)
    # Penjagaan: tokenisasi gabungan bisa berbeda tipis dari jumlah per kalimat.
    while tok.jumlah_token(teks) > batas and s1:
        s1 = s1[:-1]
        teks = " ".join(s1 + s3 + s4)
    total = tok.jumlah_token(teks)
    return {
        "teks_sumber": teks,
        "kalimat_bab1": s1, "kalimat_bab3": s3, "kalimat_bab4": s4,
        "token_bab1": sum(tok.jumlah_token(x) for x in s1), "token_bab3": t3, "token_bab4": t4,
        "kuota_bab1": kuota1, "token_total": total, "token_total_dengan_khusus": total + tok.k,
        "dipotong_bab1": p1, "dipotong_bab3": p3, "dipotong_bab4": p4,
        # True jika seluruh bab muat dalam kuotanya (bab lebih pendek dari kuota)
        "habis_bab3": len(s3) == len(bab3) and not p3,
        "habis_bab4": len(s4) == len(bab4) and not p4,
    }


def section_based_lead(kal1: list[str], kal3: list[str], kal4: list[str], median_kata: float) -> str:
    """S0: ambil kalimat ke-1 BAB I, III, IV, lalu kalimat ke-2 tiap bab, dst. secara bergiliran
    sampai jumlah kata mencapai median panjang abstrak data latih; susun ulang menurut urutan bab.
    Kalimat terakhir yang membuat jumlah kata mencapai/melewati median tetap diikutkan."""
    terpilih = {1: [], 3: [], 4: []}
    sumber = {1: kal1, 3: kal3, 4: kal4}
    jumlah, putaran = 0, 0
    maks_putaran = max(len(kal1), len(kal3), len(kal4))
    while jumlah < median_kata and putaran < maks_putaran:
        for b in (1, 3, 4):
            if putaran < len(sumber[b]) and jumlah < median_kata:
                s = sumber[b][putaran]
                terpilih[b].append(s)
                jumlah += len(s.split())
        putaran += 1
    return " ".join(terpilih[1] + terpilih[3] + terpilih[4])
