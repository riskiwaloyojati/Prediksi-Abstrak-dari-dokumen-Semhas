"""
Melihat abstrak hasil prediksi untuk dokumen bertanda teks rusak (tambahan, bukan bagian evaluasi).

Dokumen rusak berada di data validasi, sehingga tidak ikut di hasil/prediksi_uji.csv.
Skrip ini membangkitkan S0, S1 dan S2 untuk dokumen tersebut memakai pengaturan decoding yang sama
dengan langkah 05, lalu menyimpannya beserta teks sumber dan abstrak final.

Jalankan:  python lihat_dokumen_rusak.py                       (dokumen dari log_teks_rusak / koreksi manual)
           python lihat_dokumen_rusak.py --doc <doc_id>
           python lihat_dokumen_rusak.py --seed 43                (pakai checkpoint seed 43)
Hasil:     hasil/prediksi_dokumen_rusak.csv  (atau hasil/seed_N/...)
"""
from __future__ import annotations

import argparse

import pandas as pd
import torch

import config as C
from src.teks_sumber import section_based_lead
from src.model import baca_dataset, bangkitkan, muat_model
from src.tokenizer_indobart import IndoBARTTokenizer
from src.utils import baca_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", nargs="*", help="doc_id; bawaan: dokumen rusak_akhir di hasil/log_teks_rusak.csv")
    ap.add_argument("--seed", type=int, default=C.SEED_LATIH)
    args = ap.parse_args()
    CKPT, OUT = C.dir_seed(args.seed)

    if args.doc:
        target = set(args.doc)
    else:
        log = pd.read_csv(C.OUT_DIR / "log_teks_rusak.csv", encoding="utf-8")
        target = set(log.loc[log["rusak_akhir"] == True, "doc_id"])  # noqa: E712
    rek = [r for r in baca_dataset() if r["doc_id"] in target]
    if not rek:
        print("Tidak ada dokumen yang cocok (dokumen yang sudah dikeluarkan tidak ada di dataset.jsonl).")
        return
    print("Dokumen:", [r["doc_id"] for r in rek])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    stat = baca_json(C.PROCESSED_DIR / "statistik_panjang.json")
    sumber = [r["teks_sumber"] for r in rek]
    df = pd.DataFrame({"doc_id": [r["doc_id"] for r in rek], "split": [r["split"] for r in rek],
                       "teks_sumber": sumber, "abstrak_final": [r["abstrak"] for r in rek]})
    df["S0"] = [section_based_lead(r["kalimat_bab1"], r["kalimat_bab3"], r["kalimat_bab4"],
                                   stat["median_kata_abstrak_latih"]) for r in rek]
    tok = IndoBARTTokenizer.from_pretrained()
    for kode, path_model in (("S1", C.MODEL_NAME), ("S2", str(CKPT / "terbaik"))):
        model = muat_model(path_model, device)
        df[kode] = bangkitkan(model, tok, sumber, stat, device)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "prediksi_dokumen_rusak.csv", index=False, encoding="utf-8-sig")
    for r in df.itertuples():
        print(f"\n=== {r.doc_id} ({r.split}) ===")
        for k in ("abstrak_final", "S1", "S2"):
            print(f"\n[{k}]\n{getattr(r, k)[:800]}")
    print(f"\nTersimpan: {OUT / 'prediksi_dokumen_rusak.csv'}")


if __name__ == "__main__":
    main()
