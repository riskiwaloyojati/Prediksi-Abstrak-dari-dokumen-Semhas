"""
Prapemrosesan teks (Subbab 3.3.2).

Isi modul:
- bersihkan_halaman()     : hapus header/footer, nomor halaman, judul tabel/gambar
- normalisasi()           : spasi, tanda hubung putus baris, karakter rusak
- deteksi_bab()           : ambil BAB I, II, III, IV dengan ekspresi reguler
- segmentasi_kalimat()    : pemecah kalimat bahasa Indonesia berbasis aturan
- hapus_identitas()       : hapus nama, NIM, nama pembimbing
- bersihkan_abstrak()     : buang judul "ABSTRAK", identitas, kata kunci
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

# ----------------------------------------------------------------- normalisasi
_PENGGANTI = {
    "­": "",            # soft hyphen
    "​": "", "﻿": "",
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "−": "-",
    " ": " ", " ": " ", " ": " ",
    "": " ", "•": " ", "●": " ", "▪": " ", "": " ",
}


def perbaiki_karakter(teks: str) -> str:
    """NFKC (memecah ligatur ﬁ/ﬂ), ganti tanda kutip/strip khusus, buang karakter kontrol."""
    teks = unicodedata.normalize("NFKC", teks)
    for a, b in _PENGGANTI.items():
        teks = teks.replace(a, b)
    teks = "".join(c for c in teks if c in "\n\t" or unicodedata.category(c)[0] != "C")
    return teks


def gabung_tanda_hubung(teks: str) -> str:
    """Gabungkan kata yang terpotong tanda hubung di akhir baris.
    Reduplikasi (mis. 'masing-\\nmasing') tetap memakai tanda hubung."""
    def _ganti(m):
        kiri, kanan = m.group(1), m.group(2)
        akar_kiri = re.search(r"(\w+)$", kiri).group(1).lower()
        akar_kanan = re.match(r"(\w+)", kanan).group(1).lower()
        if akar_kiri == akar_kanan:
            return f"{kiri}-{kanan}"
        return f"{kiri}{kanan}"
    return re.sub(r"(\w+)-\s*\n\s*(\w+)", _ganti, teks)


def normalisasi_spasi(teks: str) -> str:
    teks = re.sub(r"[ \t]+", " ", teks)
    teks = re.sub(r" ?\n ?", "\n", teks)
    return teks.strip()


def normalisasi(teks: str) -> str:
    return normalisasi_spasi(gabung_tanda_hubung(perbaiki_karakter(teks)))


# ------------------------------------------------- header, footer, keterangan
_RE_NOMOR_HALAMAN = re.compile(r"^\s*(\d{1,3}|[ivxlcdm]{1,6})\s*$", re.I)
_RE_KETERANGAN = re.compile(r"^\s*(Gambar|Tabel|Grafik|Persamaan)\s+\d+(\.\d+)*\b", re.I)
_RE_PERSAMAAN_NOMOR = re.compile(r"^\s*\(\d+(\.\d+)*\)\s*$")


def _kunci_baris(baris: str) -> str:
    return re.sub(r"\d+", "#", baris.strip().lower())


def bersihkan_halaman(halaman: list[str], ambang: float = 0.5, tepi: int = 3) -> list[str]:
    """Hapus header/footer berulang, nomor halaman, dan judul tabel/gambar.

    Header/footer = baris pada `tepi` baris teratas/terbawah halaman yang
    (setelah angka diganti '#') muncul pada >= `ambang` dari seluruh halaman.
    """
    per_halaman = [[b for b in normalisasi(h).split("\n") if b.strip()] for h in halaman]
    hitung = Counter()
    for baris in per_halaman:
        tepian = set(_kunci_baris(b) for b in baris[:tepi] + baris[-tepi:])
        hitung.update(tepian)
    n = max(len(per_halaman), 1)
    berulang = {k for k, v in hitung.items() if n >= 5 and v / n >= ambang}

    hasil = []
    for baris in per_halaman:
        simpan = []
        for i, b in enumerate(baris):
            di_tepi = i < tepi or i >= len(baris) - tepi
            if di_tepi and _kunci_baris(b) in berulang:
                continue
            if _RE_NOMOR_HALAMAN.match(b) or _RE_PERSAMAAN_NOMOR.match(b):
                continue
            # judul tabel/gambar: baris pendek berawalan "Gambar 3.1"/"Tabel 4.2" yang
            # bukan kalimat isi (kalimat isi biasanya memuat kata kerja penjelas)
            if _RE_KETERANGAN.match(b) and len(b.split()) <= 20 and not re.search(
                    r"\b(menunjukkan|merupakan|adalah|berikut|terlihat|dapat|diperoleh)\b", b, re.I):
                continue
            simpan.append(b)
        hasil.append("\n".join(simpan))
    return hasil


# ------------------------------------------------------------- deteksi bab
_ROMAWI = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6,
           "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6}
_RE_BAB = re.compile(r"^\s*BAB\s+(VI|IV|V|I{1,3}|[1-6])\b\s*[:.\-]?\s*([A-Z][A-Z &,/\-]*)?\s*$")
_RE_PENUTUP = re.compile(r"^\s*(DAFTAR\s+PUSTAKA|DAFTAR\s+REFERENSI|REFERENSI|LAMPIRAN)\s*$")
_RE_TITIK_DAFTAR = re.compile(r"(\.\s?){5,}|…{2,}")
_RE_NO_HAL_AKHIR = re.compile(r"\s\d{1,3}\s*$")


def _baris_daftar_isi(baris: list[str], i: int) -> bool:
    """True jika baris ke-i tampak berada pada daftar isi: ada titik-titik, atau baris
    judul pendek yang diakhiri nomor halaman, pada baris itu atau 2 baris sesudahnya.
    Awalan 'BAB 1' pada baris itu sendiri tidak dianggap nomor halaman."""
    for j, b in enumerate(baris[i:i + 3]):
        if _RE_TITIK_DAFTAR.search(b):
            return True
        if j == 0:
            b = re.sub(r"^\s*BAB\s+\S+", "", b)
        if _RE_NO_HAL_AKHIR.search(b) and len(b.split()) <= 8 and not b.rstrip().endswith("."):
            return True
    return False


def _pilih(kandidat: list[tuple[int, bool]]) -> int | None:
    """Utamakan kemunculan di awal halaman (judul bab selalu dimulai pada halaman baru);
    kemunculan lain (mis. pada subbab 'Sistematika Penulisan') hanya dipakai bila tidak ada."""
    if not kandidat:
        return None
    awal = [i for i, di_awal in kandidat if di_awal]
    return awal[0] if awal else kandidat[0][0]


def deteksi_bab(teks: str | list[str]) -> dict:
    """Kembalikan {'bab1','bab2','bab3','bab4'} (teks) dan 'catatan'.

    Masukan: daftar teks per halaman (disarankan) atau satu string dengan pemisah
    halaman '\\f'. Judul bab = baris 'BAB <I–VI | 1–6>' (boleh diikuti judul kapital)
    yang bukan daftar isi; kemunculan di awal halaman diutamakan agar daftar
    'BAB I … BAB V' pada subbab Sistematika Penulisan tidak terambil.
    Akhir BAB IV = BAB V atau DAFTAR PUSTAKA/LAMPIRAN, mana yang lebih dulu.
    """
    halaman = teks if isinstance(teks, list) else teks.split("\f")
    baris, awal_hal = [], set()
    for h in halaman:
        isi = [b for b in h.split("\n") if b.strip()]
        awal_hal.update(range(len(baris), len(baris) + 3))
        baris += isi

    kand: dict[int, list] = {}
    kand_penutup = []
    for i, b in enumerate(baris):
        m = _RE_BAB.match(b)
        if m and not _baris_daftar_isi(baris, i):
            kand.setdefault(_ROMAWI[m.group(1)], []).append((i, i in awal_hal))
        elif _RE_PENUTUP.match(b) and not _baris_daftar_isi(baris, i):
            kand_penutup.append((i, i in awal_hal))
    # pilih berurutan: judul bab ke-n harus sesudah judul bab sebelumnya
    posisi, batas = {}, -1
    for n in sorted(kand):
        p = _pilih([(i, a) for i, a in kand[n] if i > batas])
        if p is not None:
            posisi[n], batas = p, p
    penutup = None
    if 4 in posisi:
        penutup = _pilih([(i, a) for i, a in kand_penutup if i > posisi[4]])

    hasil = {"bab1": "", "bab2": "", "bab3": "", "bab4": "", "catatan": []}
    urut = sorted(posisi.items(), key=lambda x: x[1])
    for idx, (nomor, mulai) in enumerate(urut):
        if nomor > 4:
            continue
        akhir = urut[idx + 1][1] if idx + 1 < len(urut) else len(baris)
        if nomor == 4 and penutup is not None and penutup > mulai:
            akhir = min(akhir, penutup)
        isi = _buang_judul(baris[mulai + 1:akhir])
        hasil[f"bab{nomor}"] = isi
    for n in (1, 3, 4):
        if n not in posisi:
            hasil["catatan"].append(f"BAB {['', 'I', 'II', 'III', 'IV'][n]} tidak terdeteksi")
    nomor_urut = [n for n, _ in urut if n <= 4]
    if nomor_urut != sorted(nomor_urut):
        hasil["catatan"].append("urutan bab tidak wajar")
    return hasil


_RE_KODE = re.compile(r"^\s*(def |class |import |from \S+ import|public |private |function |return\b|"
                      r"if\s*\(|for\s*\(|while\s*\(|echo |\$\w+\s*=|#include|//|/\*|\*/|<\?php|\}|\{)")


def _baris_kode(s: str) -> bool:
    """Baris potongan kode program (listing) — dibuang agar tidak masuk teks sumber."""
    if _RE_KODE.match(s):
        return True
    simbol = sum(c in "{}()[];$=<>\"'" for c in s)
    return len(s) >= 15 and simbol / len(s) > 0.12


_RE_SUBJUDUL = re.compile(r"^\s*(\d+(\.\d+){0,3}\.?|[A-Z]\.|[a-z]\))\s+\S")


def _buang_judul(baris: list[str]) -> str:
    """Buang baris judul bab (huruf kapital) dan subjudul bernomor yang tidak diakhiri titik;
    gabungkan sisanya menjadi paragraf."""
    simpan, buang_judul_berikut = [], False
    for b in baris:
        s = b.strip()
        if not s:
            continue
        kata = s.split()
        tanpa_titik = not s.endswith((".", ":", ";", ","))
        # nomor subbab di baris tersendiri ("1.1") -> baris judul sesudahnya juga dibuang
        if re.fullmatch(r"\d+(\.\d+){1,3}\.?", s):
            buang_judul_berikut = True
            continue
        if buang_judul_berikut:
            buang_judul_berikut = False
            if len(kata) <= 10 and tanpa_titik:
                continue
        if _baris_kode(s):
            continue
        if s.isupper() and len(kata) <= 10 and tanpa_titik:
            continue
        if _RE_SUBJUDUL.match(s) and len(kata) <= 12 and tanpa_titik:
            continue
        simpan.append(s)
    teks = " ".join(simpan)
    return re.sub(r"\s+", " ", teks).strip()


# ---------------------------------------------------- segmentasi kalimat
_SINGKATAN = [
    "dll", "dsb", "dst", "dkk", "al", "no", "hlm", "vol", "dr", "prof", "ir", "drs",
    "s.kom", "m.kom", "m.t", "s.t", "m.sc", "ph.d", "swt", "saw", "qs", "q.s", "hr", "h.r",
    "e.g", "i.e", "vs", "fig", "eq", "ref", "jl", "kab", "kec", "tbk", "pt", "cv", "st",
    "sbb", "yth", "tsb", "spt", "a.n", "u.p", "ra", "r.a",
]
_BISA_AKHIR = {"dll", "dsb", "dst", "sbb"}
_RE_PEMISAH = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")


def segmentasi_kalimat(teks: str) -> list[str]:
    """Pecah paragraf menjadi kalimat; singkatan umum, inisial, dan angka desimal dilindungi."""
    teks = re.sub(r"\s+", " ", teks).strip()
    if not teks:
        return []
    kalimat, mulai = [], 0
    for m in _RE_PEMISAH.finditer(teks):
        sebelum = teks[mulai:m.start()].rstrip()
        kata_akhir = re.search(r"(\S+)$", sebelum)
        token = kata_akhir.group(1).rstrip(".!?\"')]").lstrip("\"'([").lower() if kata_akhir else ""
        berikut = teks[m.end():m.end() + 1]
        if token in _BISA_AKHIR and berikut.isalpha() and berikut.isupper():
            pass  # "dll." di akhir kalimat diikuti huruf kapital -> tetap dipecah
        elif token in _SINGKATAN or re.fullmatch(r"[a-z]", token):
            continue  # singkatan / inisial nama
        kalimat.append(teks[mulai:m.end()].strip())
        mulai = m.end()
    sisa = teks[mulai:].strip()
    if sisa:
        kalimat.append(sisa)
    return [k for k in kalimat if len(k.split()) >= 2 or re.search(r"\w{4,}", k)]


# --------------------------------------------------------- identitas pribadi
_RE_GELAR = re.compile(r"\b(Prof|Dr|Drs|Ir|H|Hj)\.\s*|,.*$")


def varian_nama(nama: str) -> list[str]:
    """'Dr. Contoh Pembimbing, S.Si, M.Kom' -> [aslinya, 'Contoh Pembimbing']."""
    nama = str(nama).strip()
    inti = _RE_GELAR.sub("", nama).strip()
    return [nama] + ([inti] if inti != nama and len(inti.split()) >= 2 else [])


def hapus_identitas(teks: str, identitas: list[str]) -> str:
    """Hapus nama penulis, NIM, dan nama pembimbing (tidak peka huruf besar/kecil).
    Nama juga dihapus dalam bentuk tanpa gelar."""
    semua = {v for i in identitas if i and str(i).strip() and str(i) != "nan" for v in varian_nama(i)}
    for item in sorted(semua, key=len, reverse=True):
        pola = re.escape(str(item)).replace(r"\ ", r"\s+")
        teks = re.sub(rf"(?<!\w){pola}(?!\w)", " ", teks, flags=re.I)
    teks = re.sub(r"\(\s*\)", " ", teks)
    return re.sub(r"\s+", " ", teks).strip()


# ----------------------------------------------------------- abstrak final
_RE_KATA_KUNCI = re.compile(r"\b(kata\s*-?\s*kunci|keywords?)\s*[:\-–]", re.I)
_RE_ABSTRAK_LAIN = re.compile(r"\b(ABSTRACT|مستخلص\s*البحث|ملخص)\b")
_RE_JUDUL_ABSTRAK = re.compile(r"^\s*(ABSTRAK|INTISARI|RINGKASAN)\s*", re.I)


_RE_GELAR_BARIS = re.compile(
    r"(\(I{1,2}\)|\bM\.?\s?Kom\b|\bM\.?\s?T\b|\bM\.?\s?Cs\b|\bM\.?\s?Sc\b|\bM\.?\s?Si\b|\bPh\.?\s?D\b|\bDr\.|"
    r"\bS\.?\s?Kom\b|\bM\.?\s?Eng\b|\bM\.?\s?MT\b|\bLc\b|\bM\.?\s?A\b|\bIP[MU]\b|\bProf\.)", re.I)
_RE_IDENTITAS_KEPALA = re.compile(r"\bSkripsi\b|\bPembimbing\b|\b(19|20)\d\d\s*\.", re.I)


_KATA_FUNGSI_KALIMAT = {"yang", "merupakan", "adalah", "dari", "dengan", "untuk", "ini", "pada", "dalam",
                        "sebagai", "bahwa", "telah", "dapat", "akan", "oleh", "tersebut", "menjadi", "ke",
                        "dan", "di", "karena", "serta", "sehingga", "bagi", "tidak", "sangat", "masih"}


def _buang_blok_kata_kunci(sisa: str) -> str:
    """`sisa` dimulai tepat sesudah penanda "Kata kunci:". Buang baris kata kunci beserta
    lanjutannya bila terbungkus ke baris berikutnya (paling banyak 3 baris lanjutan).
    Baris lanjutan dikenali bila baris sebelumnya tidak diakhiri titik, barisnya tidak memuat
    kata fungsi kalimat (yang, merupakan, dan, di, ...), dan salah satu dari:
      - memuat koma (daftar kata kunci) dan <= 15 kata,
      - diakhiri titik dan <= 7 kata,
      - <= 7 kata dan disusul baris isi yang panjang (>= 8 kata)."""
    baris = sisa.split("\n")
    if len(baris) > 1 and not baris[0].strip():      # "Kata kunci:" lalu daftarnya di baris berikut
        baris = baris[1:]
    i, prev = 1, baris[0]
    while i < len(baris) and i <= 3:
        l = baris[i].strip()
        n = len(l.split())
        n_berikut = len(baris[i + 1].split()) if i + 1 < len(baris) else 0
        if prev.rstrip().endswith(".") or n == 0 or n > 15:
            break
        if _KATA_FUNGSI_KALIMAT & set(re.sub(r"[,;().]", " ", l.lower()).split()):
            break
        if ("," in l) or (l.endswith(".") and n <= 7) or (n <= 7 and n_berikut >= 8):
            prev, i = l, i + 1
        else:
            break
    return "\n".join(baris[i:])


def bersihkan_abstrak(teks: str, identitas: list[str] | None = None) -> str:
    """Buang judul 'ABSTRAK', paragraf identitas (Nama. Tahun. Judul. Skripsi. ... Pembimbing: ...),
    blok kata kunci (termasuk lanjutannya yang terbungkus ke baris berikutnya), abstrak bahasa lain
    yang ikut tersalin, nomor halaman di akhir, dan identitas penulis/pembimbing."""
    teks = normalisasi(teks)
    teks = _RE_JUDUL_ABSTRAK.sub("", teks)
    # abstrak bahasa Inggris/Arab yang ikut tersalin
    m = _RE_ABSTRAK_LAIN.search(teks)
    if m and m.start() > 200:
        teks = teks[:m.start()]
    # abstrak kedua (Inggris/Arab) tanpa judul baku: baris judul "ABSTRA..." (termasuk salah ketik)
    # atau kepala identitas kedua "Nama. 2023. Judul..." di bagian belakang teks
    for pola in (r"\n\s*ABSTRA\S*\s*\n", r"\n[^\n]{3,80}\.\s*(19|20)\d\d\s*\.\s"):
        m = re.search(pola, teks[int(0.3 * len(teks)):])
        if m:
            teks = teks[:int(0.3 * len(teks)) + m.start()]
    # nomor halaman yang ikut sebagai baris terakhir (mis. "13." atau "xiv")
    baris = teks.rstrip().split("\n")
    while baris and re.fullmatch(r"\s*(\d{1,3}|[ivxlcdm]{1,6})\s*\.?\s*", baris[-1], re.I):
        baris.pop()
    teks = "\n".join(baris)

    m = _RE_KATA_KUNCI.search(teks)
    sudah_tanpa_identitas = False
    if m and m.start() <= 0.6 * len(teks):
        # format UIN Malang: [identitas] -> Kata kunci -> isi. Seluruh bagian sebelum kata kunci
        # adalah paragraf identitas bila memuat penanda identitas (Skripsi/Pembimbing/tahun).
        kepala = teks[:m.start()]
        if _RE_IDENTITAS_KEPALA.search(kepala) and len(kepala) < 1500:
            teks = _buang_blok_kata_kunci(teks[m.end():])
            sudah_tanpa_identitas = True
        else:
            teks = kepala + "\n" + _buang_blok_kata_kunci(teks[m.end():])
    elif m:
        teks = teks[:m.start()]                     # kata kunci di akhir abstrak

    if not sudah_tanpa_identitas:
        awal = teks[:900]
        m = re.search(r"Pembimbing\s*:?.*?(?:\n|$)", awal, re.I | re.S)
        if m:
            teks = teks[m.end():]
            # nama pembimbing yang terbungkus ke baris berikutnya (mis. "(II) Dr. B, M.Kom")
            baris = teks.split("\n")
            while baris and len(baris[0].split()) <= 15 and _RE_GELAR_BARIS.search(baris[0]):
                baris.pop(0)
            teks = "\n".join(baris)
        else:
            # kepala identitas tanpa kata "Pembimbing": "Nama. 2022. Judul. Skripsi. ... Malang."
            k = re.match(r"^[^\n]{0,120}\b(19|20)\d\d\s*\..{0,700}?\bSkripsi\b.{0,400}?\bMalang\s*\.", teks, re.S)
            if k:
                teks = teks[k.end():]
            elif re.match(r"^[^\n]{0,400}\bSkripsi\b[^\n]*\n", teks, re.I):
                teks = teks.split("\n", 1)[1]
    if identitas:
        teks = hapus_identitas(teks, identitas)
    teks = re.sub(r"\s+", " ", teks).strip()
    teks = re.sub(r"\.\s+\.$", ".", teks)          # titik ganda di akhir
    return teks


# ------------------------------------------------------------- utilitas kata
_STOP_ID = {"yang", "dan", "di", "dengan", "untuk", "dalam", "pada", "ini", "dari", "adalah",
            "sebagai", "oleh", "penelitian", "data", "menggunakan", "tersebut", "dapat"}
_STOP_EN = {"the", "of", "and", "to", "in", "is", "this", "with", "for", "that", "was", "are"}


def kata(teks: str) -> list[str]:
    """Tokenisasi kata sederhana (huruf kecil, alfanumerik) — dipakai untuk statistik."""
    return re.findall(r"[0-9a-zà-ÿ]+", teks.lower())


def tampak_bahasa_indonesia(teks: str) -> bool:
    k = kata(teks)
    if len(k) < 30:
        return False
    return sum(w in _STOP_ID for w in k) > 2 * sum(w in _STOP_EN for w in k)


def ada_aksara_arab(teks: str) -> bool:
    return bool(re.search(r"[؀-ۿ]", teks))
