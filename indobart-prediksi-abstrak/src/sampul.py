"""
Pembacaan identitas dari halaman awal PDF skripsi (format UIN Maulana Malik Ibrahim Malang)
dan pengambilan halaman ABSTRAK dari skripsi final.

Format sampul yang diasumsikan:
    JUDUL SKRIPSI (huruf kapital, 1–4 baris)
    SKRIPSI / PROPOSAL SKRIPSI / SEMINAR HASIL
    Oleh :
    NAMA MAHASISWA
    NIM. 200605110015
    PROGRAM STUDI TEKNIK INFORMATIKA ... MALANG
    2026
Semua fungsi bekerja pada daftar teks per halaman agar dapat diuji tanpa PyMuPDF.
"""
from __future__ import annotations

import re

from src.teks import _RE_NOMOR_HALAMAN, normalisasi

# NIM UIN Malang: 8 digit (angkatan lama, mis. 12345678) atau 12 digit (mis. 200605110015)
_RE_NIM = re.compile(r"NIM\.?\s*:?\s*(\d{8}(?:\d{4})?)\b", re.I)
_RE_TAHUN = re.compile(r"\b(20[12]\d)\b")
_PENANDA_JENIS = re.compile(r"^(PROPOSAL\s+)?(SKRIPSI|SEMINAR\s+HASIL|TUGAS\s+AKHIR)\b", re.I)
_ABAIKAN_JUDUL = re.compile(r"^(HALAMAN\s+(JUDUL|SAMPUL)|LEMBAR\s+\w+)$", re.I)


def _baris(teks: str) -> list[str]:
    return [b.strip() for b in normalisasi(teks).split("\n") if b.strip()]


def baca_sampul(halaman: list[str]) -> dict:
    """Ambil NIM, nama, judul, tahun dari sampul (halaman pertama yang memuat 'Oleh')."""
    hasil = {"nim": "", "nama": "", "judul": "", "tahun_sampul": ""}
    for teks in halaman[:3]:
        b = _baris(teks)
        i_oleh = next((i for i, x in enumerate(b) if re.match(r"^oleh\s*:?$", x, re.I)), None)
        if i_oleh is None:
            continue
        # nama: baris setelah "Oleh" sampai baris NIM
        nama = []
        for x in b[i_oleh + 1:i_oleh + 4]:
            if re.search(r"\bNIM\b", x, re.I) or _RE_NIM.search(x):
                break
            nama.append(x)
        hasil["nama"] = " ".join(nama).title()
        # judul: baris sebelum penanda jenis dokumen (SKRIPSI/...)
        i_jenis = next((i for i, x in enumerate(b[:i_oleh]) if _PENANDA_JENIS.match(x)), i_oleh)
        judul = [x for x in b[:i_jenis] if not _ABAIKAN_JUDUL.match(x)]
        hasil["judul"] = re.sub(r"\s+", " ", " ".join(judul)).strip()
        m = _RE_NIM.search(" ".join(b[i_oleh:]))
        hasil["nim"] = m.group(1) if m else ""
        tahun = _RE_TAHUN.findall(" ".join(b[i_oleh:]))
        hasil["tahun_sampul"] = tahun[-1] if tahun else ""
        break
    if not hasil["nim"]:  # cadangan: NIM di 3 halaman pertama mana saja
        m = _RE_NIM.search(" ".join(halaman[:3]))
        hasil["nim"] = m.group(1) if m else ""
    hasil["judul"] = re.sub(r"\s*HALAMAN\s+(JUDUL|SAMPUL)\s*", " ", hasil["judul"]).strip()
    return hasil


def nama_bertanda_nip(halaman: list[str], maks_halaman: int = 12) -> list[str]:
    """Nama pada lembar persetujuan/pengesahan = baris tepat sebelum baris 'NIP.'.
    Dipakai sebagai daftar identitas (pembimbing, penguji) yang dihapus dari teks."""
    nama = []
    for teks in halaman[:maks_halaman]:
        b = _baris(teks)
        for i, x in enumerate(b):
            if re.match(r"^NIP\.?\s*:?\s*\d", x, re.I) and i > 0:
                kandidat = re.sub(r"^\(|\)$", "", b[i - 1]).strip()
                if 2 <= len(kandidat.split()) <= 10 and not re.search(r"\d{5,}", kandidat):
                    nama.append(kandidat)
    return list(dict.fromkeys(nama))


_RE_JUDUL_ABSTRAK = re.compile(r"^ABSTRAK$", re.I)
_RE_AKHIR_ABSTRAK = re.compile(r"^(ABSTRACT|مستخلص\s*البحث|ملخص|KATA\s+PENGANTAR|DAFTAR\s+ISI|BAB\s+I\b|"
                               r"HALAMAN\s+PERSEMBAHAN|MOTTO)", re.I)


def ambil_abstrak(halaman: list[str], maks_halaman: int = 25) -> str:
    """Cari halaman yang memuat baris 'ABSTRAK' (bukan daftar isi), ambil teks sampai
    penanda bagian berikutnya (ABSTRACT, mustakhlas, KATA PENGANTAR, DAFTAR ISI, BAB I).
    Abstrak boleh berlanjut ke halaman berikutnya. Nomor halaman dibuang."""
    for p in range(min(maks_halaman, len(halaman))):
        b = _baris(halaman[p])
        idx = next((i for i, x in enumerate(b) if _RE_JUDUL_ABSTRAK.match(x)), None)
        if idx is None:
            continue
        if any(re.search(r"(\.\s?){5,}", x) for x in b):  # halaman daftar isi
            continue
        kumpulan = []
        for q, baris in enumerate([b[idx + 1:]] + [_baris(h) for h in halaman[p + 1:p + 3]]):
            selesai = False
            for x in baris:
                if _RE_AKHIR_ABSTRAK.match(x):
                    selesai = True
                    break
                if _RE_NOMOR_HALAMAN.match(x):
                    continue
                kumpulan.append(x)
            if selesai:
                break
        return "\n".join(kumpulan).strip()
    return ""


def pembimbing_dari_abstrak(abstrak: str) -> list[str]:
    """Paragraf identitas abstrak: '... Pembimbing: (I) Nama, Gelar (II) Nama, Gelar.'
    Cadangan bila lembar persetujuan berupa gambar."""
    t = re.sub(r"\s+", " ", abstrak[:900])
    m = re.search(r"Pembimbing\s*:?\s*\(I\)\s*(.+?)\s*\(II\)\s*(.+?)(?:\.\s*(?=Kata\s+Kunci|[A-Z][a-z]+\s+[a-z])|$)", t)
    if not m:
        return []
    return [x.strip(" .,") for x in m.groups()]


def tahun_dari_abstrak(abstrak: str) -> str:
    """Paragraf identitas abstrak UIN Malang: 'Nama, NIM. 2026. Judul. Skripsi. ...'"""
    m = _RE_TAHUN.search(abstrak[:400])
    return m.group(1) if m else ""
