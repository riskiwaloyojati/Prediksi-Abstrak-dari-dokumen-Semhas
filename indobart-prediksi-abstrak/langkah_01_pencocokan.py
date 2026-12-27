"""
LANGKAH 01 — Pencocokan dokumen seminar hasil dengan abstrak final (Subbab 3.2.3, Gambar 3.3).

Masukan
  data/raw/metadata_semhas.csv : file_pdf, nim, nama, judul_semhas, pembimbing, tanggal_versi
                                 (nim boleh kosong -> dicari otomatis dari halaman sampul PDF)
  data/raw/etheses.csv         : nim, nama, judul_final, tahun, abstrak, url
  data/raw/cek_manual.csv      : (opsional) doc_id, keputusan [terima/tolak], catatan
Keluaran
  data/processed/pasangan.csv          : pasangan yang lolos pencocokan
  data/raw/cek_manual.csv              : dibuat/ditambah baris yang perlu diperiksa manual
  hasil/seleksi_01_pencocokan.json     : jumlah dokumen per tahap (bahan Tabel/Gambar alur seleksi)
  hasil/log_pencocokan.csv             : SATU BARIS PER PDF SEMHAS dengan status akhir tahap ini:
        cocok | dikeluarkan_versi_lama | tanpa_pasangan | perlu_cek_manual | ditolak_manual |
        dikeluarkan_tahun | dikeluarkan_abstrak  (+ kolom alasan)

Jalankan:  python langkah_01_pencocokan.py
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

import config as C
from src.teks import bersihkan_abstrak, kata, tampak_bahasa_indonesia
from src.utils import simpan_json


def norm_nama(s) -> str:
    return " ".join(kata(str(s))) if pd.notna(s) else ""


def norm_nim(s) -> str:
    return re.sub(r"\D", "", str(s)) if pd.notna(s) else ""


def kemiripan_judul(a: str, b: str) -> float:
    """Rasio kata yang sama (Jaccard atas himpunan kata)."""
    x, y = set(kata(a)), set(kata(b))
    return len(x & y) / len(x | y) if x | y else 0.0


def nim_dari_pdf(path: Path) -> str:
    try:
        from src.utils import buka_pdf
        with buka_pdf(path) as d:
            teks = " ".join(d[i].get_text() for i in range(min(3, len(d))))
        m = re.search(r"NIM\.?\s*:?\s*(\d{8}(?:\d{4})?)\b", teks, re.I)  # NIM 8 atau 12 digit
        return m.group(1) if m else ""
    except Exception:
        return ""


def main():
    semhas = pd.read_csv(C.META_SEMHAS_CSV, dtype=str, encoding="utf-8").fillna("")
    eth = pd.read_csv(C.ETHESES_CSV, dtype=str, encoding="utf-8").fillna("")
    alur = {"dokumen_semhas_awal": len(semhas), "abstrak_etheses_awal": len(eth)}

    # NIM kosong -> cari di sampul PDF
    for i, r in semhas.iterrows():
        if not norm_nim(r["nim"]):
            semhas.at[i, "nim"] = nim_dari_pdf(C.PDF_DIR / r["file_pdf"])
    semhas["nim_n"] = semhas["nim"].map(norm_nim)
    semhas["nama_n"] = semhas["nama"].map(norm_nama)
    eth["nim_n"] = eth["nim"].map(norm_nim)
    eth["nama_n"] = eth["nama"].map(norm_nama)

    # Versi ganda: ambil versi terakhir per mahasiswa
    kunci = semhas["nim_n"].where(semhas["nim_n"] != "", semhas["nama_n"])
    semhas["_kunci"] = kunci
    semhas["_tgl"] = pd.to_datetime(semhas["tanggal_versi"], errors="coerce")
    semua = semhas.copy()
    semhas = semhas.sort_values(["_kunci", "_tgl"]).groupby("_kunci", as_index=False).tail(1)
    versi_lama = semua[~semua["file_pdf"].isin(semhas["file_pdf"])]
    alur["setelah_buang_versi_ganda"] = len(semhas)

    # Cocokkan: NIM dulu, lalu nama
    baris = []
    for _, r in semhas.iterrows():
        cocok, cara = pd.DataFrame(), ""
        if r["nim_n"]:
            cocok, cara = eth[eth["nim_n"] == r["nim_n"]], "nim"
        if cocok.empty and r["nama_n"]:
            cocok, cara = eth[eth["nama_n"] == r["nama_n"]], "nama"
        if cocok.empty:
            baris.append({**r, "status": "tanpa_pasangan"})
            continue
        e = cocok.iloc[0]
        sim = kemiripan_judul(r["judul_semhas"], e["judul_final"])
        baris.append({**r, "cara_cocok": cara, "judul_final": e["judul_final"], "tahun": e["tahun"],
                      "abstrak_mentah": e["abstrak"], "url": e.get("url", ""), "nama_eth": e["nama"],
                      "pembimbing": ";".join(x for x in [r.get("pembimbing", ""), e.get("pembimbing", "")] if x),
                      "kemiripan_judul": round(sim, 3),
                      "status": "cocok" if sim >= C.AMBANG_KEMIRIPAN_JUDUL else "perlu_cek_manual"})
    df = pd.DataFrame(baris)
    df["doc_id"] = df["file_pdf"].map(lambda f: Path(f).stem)
    alur["tanpa_pasangan_etheses"] = int((df["status"] == "tanpa_pasangan").sum())
    alur["cocok_nim"] = int((df.get("cara_cocok") == "nim").sum())
    alur["cocok_nama"] = int((df.get("cara_cocok") == "nama").sum())
    alur["perlu_cek_manual"] = int((df["status"] == "perlu_cek_manual").sum())

    # Keputusan manual (judul berubah setelah semhas -> bandingkan isi BAB I)
    manual = pd.read_csv(C.CEK_MANUAL_CSV, dtype=str, encoding="utf-8").fillna("") if C.CEK_MANUAL_CSV.exists() \
        else pd.DataFrame(columns=["doc_id", "judul_semhas", "judul_final", "kemiripan_judul", "keputusan", "catatan"])
    perlu = df[df["status"] == "perlu_cek_manual"]
    baru = perlu[~perlu["doc_id"].isin(manual["doc_id"])][["doc_id", "judul_semhas", "judul_final", "kemiripan_judul"]]
    if len(baru):
        manual = pd.concat([manual, baru.assign(keputusan="", catatan="")], ignore_index=True)
        manual.to_csv(C.CEK_MANUAL_CSV, index=False, encoding="utf-8")
        print(f"[!] {len(baru)} pasangan baru perlu dicek manual -> isi kolom 'keputusan' (terima/tolak) di {C.CEK_MANUAL_CSV}")
    putusan = dict(zip(manual["doc_id"], manual["keputusan"].str.lower().str.strip()))
    keputusan = df["doc_id"].map(putusan)
    terima = (df["status"] == "perlu_cek_manual") & (keputusan == "terima")
    tolak = (df["status"] == "perlu_cek_manual") & (keputusan == "tolak")
    df.loc[terima, "status"] = "cocok"
    df.loc[tolak, "status"] = "ditolak_manual"
    alur["cek_manual_diterima"] = int(terima.sum())
    alur["cek_manual_ditolak"] = int(tolak.sum())
    alur["cek_manual_belum_diputuskan"] = int((df["status"] == "perlu_cek_manual").sum())

    df["alasan"] = ""
    df.loc[df["status"] == "tanpa_pasangan", "alasan"] = "tidak ditemukan pasangan skripsi final (NIM/nama)"
    df.loc[df["status"] == "perlu_cek_manual", "alasan"] = "kemiripan judul rendah; keputusan manual belum diisi"
    df.loc[df["status"] == "ditolak_manual", "alasan"] = "ditolak pada pemeriksaan manual"

    ok = df[df["status"] == "cocok"].copy()
    # Tahun 2022–2026
    ok["tahun"] = pd.to_numeric(ok["tahun"], errors="coerce")
    luar = ~ok["tahun"].isin(C.TAHUN_VALID)
    alur["di_luar_tahun_2022_2026"] = int(luar.sum())
    df.loc[ok.index[luar], "status"] = "dikeluarkan_tahun"
    df.loc[ok.index[luar], "alasan"] = ok.loc[luar, "tahun"].map(lambda t: f"tahun skripsi {t} di luar 2022–2026")
    ok = ok[~luar]

    # Abstrak final utuh & berbahasa Indonesia
    def _abs(r):
        ident = [r["nama"], r["nama_eth"], r["nim"]] + str(r.get("pembimbing", "")).split(";")
        return bersihkan_abstrak(r["abstrak_mentah"], ident)
    ok["abstrak"] = ok.apply(_abs, axis=1)
    def _alasan_abstrak(a):
        if len(kata(a)) < C.MIN_KATA_ABSTRAK:
            return f"abstrak final tidak utuh ({len(kata(a))} kata < {C.MIN_KATA_ABSTRAK})"
        if not tampak_bahasa_indonesia(a):
            return "abstrak final bukan bahasa Indonesia"
        return ""
    al = ok["abstrak"].map(_alasan_abstrak)
    rusak = al != ""
    alur["abstrak_tidak_utuh_atau_bukan_indonesia"] = int(rusak.sum())
    df.loc[ok.index[rusak], "status"] = "dikeluarkan_abstrak"
    df.loc[ok.index[rusak], "alasan"] = al[rusak]
    ok = ok[~rusak]
    alur["pasangan_lolos_pencocokan"] = len(ok)

    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    kolom = ["doc_id", "file_pdf", "nim", "nama", "pembimbing", "judul_semhas", "judul_final",
             "kemiripan_judul", "cara_cocok", "tahun", "abstrak", "url"]
    ok[kolom].to_csv(C.PROCESSED_DIR / "pasangan.csv", index=False, encoding="utf-8")
    vl = versi_lama.assign(doc_id=versi_lama["file_pdf"].map(lambda f: Path(f).stem),
                           status="dikeluarkan_versi_lama", alasan="versi ganda; dipakai versi terakhir")
    log = pd.concat([df, vl], ignore_index=True)
    log = log.drop(columns=["abstrak_mentah", "nim_n", "nama_n", "_kunci", "_tgl"], errors="ignore")
    log.to_csv(C.OUT_DIR / "log_pencocokan.csv", index=False, encoding="utf-8")
    print(log["status"].value_counts().to_string(), "\n")
    simpan_json(alur, C.OUT_DIR / "seleksi_01_pencocokan.json")
    for k, v in alur.items():
        print(f"{k:45s} {v}")


if __name__ == "__main__":
    main()
