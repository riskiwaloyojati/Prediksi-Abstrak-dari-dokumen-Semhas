"""
LANGKAH 02 — Ekstraksi & prapemrosesan dokumen seminar hasil (Subbab 3.3.2, Gambar 3.4).

Untuk setiap pasangan pada data/processed/pasangan.csv:
  1. ekstraksi teks PDF per halaman (PyMuPDF)
  2. buang header/footer, nomor halaman, judul tabel/gambar
  3. normalisasi spasi, tanda hubung, karakter rusak (angka & istilah teknis tidak dihapus)
  4. deteksi BAB I, II, III, IV (BAB II hanya untuk analisis, bukan masukan model);
     teks sebelum BAB I (termasuk draf abstrak) dan setelah BAB IV (BAB V, daftar pustaka)
     otomatis tidak terambil
  5. hapus identitas (nama, NIM, pembimbing)
  6. segmentasi kalimat BAB I, III, IV
Keluaran
  data/interim/<doc_id>.json
  hasil/log_ekstraksi.csv               : status + panjang bab tiap dokumen
  hasil/cek_bab_sampel.csv              : sampel 10% untuk diperiksa manual (awal & akhir tiap bab)
  hasil/seleksi_02_ekstraksi.json
"""
from __future__ import annotations

import pandas as pd

import config as C
from src.teks import (ada_aksara_arab, bersihkan_halaman, deteksi_bab, hapus_identitas,
                      segmentasi_kalimat)
from src.utils import simpan_json


def ekstrak_pdf(path) -> list[str]:
    from src.utils import buka_pdf
    with buka_pdf(path) as d:
        return [hal.get_text("text") for hal in d]


def proses_satu(r) -> dict:
    hasil = {"doc_id": r["doc_id"], "status": "ok", "alasan": ""}
    try:
        halaman = ekstrak_pdf(C.PDF_DIR / r["file_pdf"])
    except Exception as e:
        return {**hasil, "status": "dikeluarkan", "alasan": f"PDF gagal dibuka: {e}"}
    rerata_kar = sum(len(h.strip()) for h in halaman) / max(len(halaman), 1)
    hasil["n_halaman"] = len(halaman)
    hasil["karakter_per_halaman"] = round(rerata_kar)
    if rerata_kar < C.MIN_KARAKTER_PER_HALAMAN:
        return {**hasil, "status": "dikeluarkan", "alasan": "ekstraksi rusak/hasil pindai"}

    bab = deteksi_bab(bersihkan_halaman(halaman))  # per halaman: judul bab di awal halaman diutamakan
    identitas = [r["nama"], r["nim"]] + [p for p in str(r.get("pembimbing", "")).split(";")]
    for b in ("bab1", "bab2", "bab3", "bab4"):
        bab[b] = hapus_identitas(bab[b], identitas)
        hasil[f"kata_{b}"] = len(bab[b].split())
    if bab["catatan"]:
        return {**hasil, "status": "dikeluarkan", "alasan": "; ".join(bab["catatan"])}
    pendek = [b for b in ("bab1", "bab3", "bab4") if hasil[f"kata_{b}"] < C.MIN_KATA_PER_BAB]
    if pendek:
        return {**hasil, "status": "dikeluarkan", "alasan": f"bab tidak lengkap: {pendek}"}

    for b in ("bab1", "bab3", "bab4"):
        hasil[f"kalimat_{b}"] = segmentasi_kalimat(bab[b])
        hasil[f"n_kalimat_{b}"] = len(hasil[f"kalimat_{b}"])
    for b in ("bab1", "bab2", "bab3", "bab4"):
        hasil[f"teks_{b}"] = bab[b]
    hasil["ada_aksara_arab"] = any(ada_aksara_arab(bab[b]) for b in ("bab1", "bab3", "bab4"))
    return hasil


def main():
    pas = pd.read_csv(C.PROCESSED_DIR / "pasangan.csv", dtype=str, encoding="utf-8").fillna("")
    C.INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    log = []
    for _, r in pas.iterrows():
        h = proses_satu(r)
        if h["status"] == "ok":
            simpan_json(h, C.INTERIM_DIR / f"{r['doc_id']}.json")
        log.append({k: v for k, v in h.items() if not k.startswith(("kalimat_", "teks_"))}
                   | {"awal_bab1": h.get("teks_bab1", "")[:150], "akhir_bab1": h.get("teks_bab1", "")[-150:],
                      "awal_bab3": h.get("teks_bab3", "")[:150], "akhir_bab3": h.get("teks_bab3", "")[-150:],
                      "awal_bab4": h.get("teks_bab4", "")[:150], "akhir_bab4": h.get("teks_bab4", "")[-150:]})
        print(f"{r['doc_id']:30s} {h['status']:12s} {h['alasan']}")
    log = pd.DataFrame(log)
    log.to_csv(C.OUT_DIR / "log_ekstraksi.csv", index=False, encoding="utf-8")
    ok = log[log["status"] == "ok"]
    ok.sample(frac=0.10, random_state=C.SEED).to_csv(C.OUT_DIR / "cek_bab_sampel.csv", index=False) if len(ok) else None

    alur = {"masuk_ekstraksi": len(log),
            "ekstraksi_rusak_pindai": int(log["alasan"].str.contains("pindai|gagal", na=False).sum()),
            "bab_tidak_terdeteksi_atau_tidak_lengkap": int(log["alasan"].str.contains("BAB|bab|urutan", na=False).sum()),
            "lolos_prapemrosesan": len(ok),
            "dokumen_mengandung_aksara_arab": int(ok.get("ada_aksara_arab", pd.Series(dtype=bool)).fillna(False).astype(bool).sum())}
    simpan_json(alur, C.OUT_DIR / "seleksi_02_ekstraksi.json")
    print(alur)
    print(f"\nPeriksa manual sampel deteksi bab di {C.OUT_DIR / 'cek_bab_sampel.csv'}")


if __name__ == "__main__":
    main()
