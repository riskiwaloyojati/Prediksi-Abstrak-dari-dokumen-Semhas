"""
LANGKAH 00 — Membaca identitas & abstrak dari PDF untuk mengisi kedua CSV secara otomatis.

Masukan
  data/raw/semhas_pdf/*.pdf   : dokumen seminar hasil (repositori prodi)
  data/raw/final_pdf/*.pdf    : skripsi final yang telah disahkan (diunduh dari etheses)
Keluaran
  data/raw/metadata_semhas.csv : file_pdf, nim, nama, judul_semhas, pembimbing, tanggal_versi
  data/raw/etheses.csv         : nim, nama, judul_final, tahun, abstrak, url (= nama berkas PDF final), pembimbing
  hasil/log_baca_pdf.csv       : status tiap berkas (apa yang gagal dibaca)
  hasil/seleksi_00_baca_pdf.json

Catatan
  - pembimbing = nama tepat di atas "NIP." pada lembar persetujuan/pengesahan, ditambah nama
    pembimbing pada paragraf identitas abstrak final (bila lembar persetujuan berupa gambar);
    hanya dipakai untuk menghapus identitas dari teks.
  - tanggal_versi = waktu modifikasi berkas (dipakai jika ada >1 versi semhas per mahasiswa).
  - CSV lama dicadangkan sebagai *.bak sebelum ditimpa.
  - PERIKSA hasilnya (terutama kolom yang kosong) sebelum lanjut ke langkah 01.
"""
from __future__ import annotations

import shutil
from datetime import datetime

import pandas as pd

import config as C
from src.sampul import (ambil_abstrak, baca_sampul, nama_bertanda_nip, pembimbing_dari_abstrak,
                        tahun_dari_abstrak)
from src.utils import simpan_json


def baca_halaman(path, n=25) -> list[str]:
    from src.utils import buka_pdf
    with buka_pdf(path) as d:
        return [d[i].get_text("text") for i in range(min(n, len(d)))]


def cadangkan(path):
    if path.exists():
        shutil.copy(path, path.with_suffix(path.suffix + ".bak"))


def main():
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    log, semhas, final = [], [], []

    for f in sorted(C.PDF_DIR.glob("*.pdf")):
        try:
            hal = baca_halaman(f, 12)
            s = baca_sampul(hal)
            pemb = [n for n in nama_bertanda_nip(hal) if n.lower() != s["nama"].lower()]
        except Exception as e:
            log.append({"jenis": "semhas", "file": f.name, "status": f"gagal dibuka: {e}"}); continue
        semhas.append({"file_pdf": f.name, "nim": s["nim"], "nama": s["nama"], "judul_semhas": s["judul"],
                       "pembimbing": ";".join(pemb),
                       "tanggal_versi": datetime.fromtimestamp(f.stat().st_mtime).date().isoformat()})
        kosong = [k for k in ("nim", "nama", "judul") if not s[k]]
        log.append({"jenis": "semhas", "file": f.name, "status": "ok" if not kosong else f"kosong: {kosong}"})

    for f in sorted(C.FINAL_PDF_DIR.glob("*.pdf")):
        try:
            hal = baca_halaman(f, 25)
            s = baca_sampul(hal)
            abstrak = ambil_abstrak(hal)
        except Exception as e:
            log.append({"jenis": "final", "file": f.name, "status": f"gagal dibuka: {e}"}); continue
        tahun = s["tahun_sampul"] or tahun_dari_abstrak(abstrak)
        pemb = list(dict.fromkeys(pembimbing_dari_abstrak(abstrak) + nama_bertanda_nip(hal)))
        pemb = [n for n in pemb if n.lower() != s["nama"].lower()]
        final.append({"nim": s["nim"], "nama": s["nama"], "judul_final": s["judul"], "tahun": tahun,
                      "abstrak": abstrak, "url": f.name, "pembimbing": ";".join(pemb)})
        kosong = [k for k, v in (("nim", s["nim"]), ("nama", s["nama"]), ("judul", s["judul"]),
                                 ("tahun", tahun), ("abstrak", abstrak)) if not v]
        log.append({"jenis": "final", "file": f.name, "status": "ok" if not kosong else f"kosong: {kosong}"})

    cadangkan(C.META_SEMHAS_CSV); cadangkan(C.ETHESES_CSV)
    pd.DataFrame(semhas).to_csv(C.META_SEMHAS_CSV, index=False, encoding="utf-8")
    pd.DataFrame(final).to_csv(C.ETHESES_CSV, index=False, encoding="utf-8")
    log = pd.DataFrame(log)
    log.to_csv(C.OUT_DIR / "log_baca_pdf.csv", index=False, encoding="utf-8")

    ringkas = {
        "pdf_semhas": int((log.jenis == "semhas").sum()),
        "pdf_semhas_identitas_lengkap": int(((log.jenis == "semhas") & (log.status == "ok")).sum()),
        "pdf_final": int((log.jenis == "final").sum()),
        "pdf_final_lengkap": int(((log.jenis == "final") & (log.status == "ok")).sum()),
        "pdf_final_abstrak_tidak_ditemukan": int(log.status.str.contains("abstrak", na=False).sum()),
    }
    simpan_json(ringkas, C.OUT_DIR / "seleksi_00_baca_pdf.json")
    for k, v in ringkas.items():
        print(f"{k:40s} {v}")
    print(f"\nPeriksa baris berstatus selain 'ok' di {C.OUT_DIR / 'log_baca_pdf.csv'}; "
          f"lengkapi manual di CSV bila perlu, lalu jalankan langkah 01.")


if __name__ == "__main__":
    main()
