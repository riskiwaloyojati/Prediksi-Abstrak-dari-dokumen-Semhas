"""
LANGKAH 02b — Seberapa berbeda dokumen seminar hasil dengan skripsi final? (Subbab 2.1, 2.1.1)

Proposal mengasumsikan dokumen semhas masih dapat berubah sebelum disahkan. Skrip ini
mengukurnya untuk setiap pasangan yang lolos langkah 02, sebagai deskripsi dataset di Bab IV:
  - kemiripan urutan kata BAB I, III, IV semhas vs final (difflib, 0–100)
  - apakah dokumen semhas memuat draf abstrak, dan seberapa mirip dengan abstrak final
    (draf abstrak TIDAK pernah dipakai sebagai masukan model; pengukuran ini hanya deskriptif)

Masukan : pasangan.csv (kolom url = nama berkas PDF final), data/interim/*.json, PDF semhas & final
Keluaran: hasil/tabel_perbedaan_versi.csv (per dokumen), hasil/ringkasan_perbedaan_versi.json
"""
from __future__ import annotations

import difflib

import pandas as pd

import config as C
from langkah_02_ekstraksi import ekstrak_pdf
from src.metrik import proporsi_ngram_baru
from src.sampul import ambil_abstrak
from src.teks import bersihkan_abstrak, bersihkan_halaman, deteksi_bab
from src.utils import baca_json, simpan_json


def mirip(a: str, b: str) -> float:
    if not a or not b:
        return float("nan")
    return difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio() * 100


def main():
    pas = pd.read_csv(C.PROCESSED_DIR / "pasangan.csv", dtype=str).fillna("")
    baris = []
    for _, r in pas.iterrows():
        f_int = C.INTERIM_DIR / f"{r['doc_id']}.json"
        f_final = C.FINAL_PDF_DIR / r["url"]
        if not f_int.exists() or not f_final.exists():
            continue
        semhas = baca_json(f_int)
        final = deteksi_bab(bersihkan_halaman(ekstrak_pdf(f_final)))
        ident = [r["nama"], r["nim"]] + r["pembimbing"].split(";")
        draf = bersihkan_abstrak(ambil_abstrak(ekstrak_pdf(C.PDF_DIR / r["file_pdf"])[:25]), ident)
        baris.append({
            "doc_id": r["doc_id"], "tahun": r["tahun"],
            **{f"kemiripan_{b}": mirip(semhas[f"teks_{b}"], final[b]) for b in ("bab1", "bab3", "bab4")},
            "ada_draf_abstrak": bool(draf),
            "draf_identik_final": bool(draf) and draf == r["abstrak"],
            "trigram_abstrak_final_tidak_ada_di_draf": proporsi_ngram_baru(r["abstrak"], draf, 3) if draf else float("nan"),
        })
    df = pd.DataFrame(baris)
    df.round(2).to_csv(C.OUT_DIR / "tabel_perbedaan_versi.csv", index=False)
    n = len(df)
    ringkas = {
        "jumlah_pasangan_dibandingkan": n,
        **{f"rerata_kemiripan_{b}": float(df[f"kemiripan_{b}"].mean()) for b in ("bab1", "bab3", "bab4")},
        "persen_dokumen_bab1_3_4_identik(>=99.5)": float(
            (df[["kemiripan_bab1", "kemiripan_bab3", "kemiripan_bab4"]] >= 99.5).all(axis=1).mean() * 100),
        "persen_semhas_memuat_draf_abstrak": float(df["ada_draf_abstrak"].mean() * 100),
        "persen_draf_identik_dengan_abstrak_final": float(df["draf_identik_final"].mean() * 100),
    }
    simpan_json(ringkas, C.OUT_DIR / "ringkasan_perbedaan_versi.json")
    for k, v in ringkas.items():
        print(f"{k:45s} {v:.2f}" if isinstance(v, float) else f"{k:45s} {v}")


if __name__ == "__main__":
    main()
