"""
LANGKAH 05 — Prediksi abstrak pada data uji untuk S0, S1, S2 (Subbab 3.6, Tabel 3.4).

  S0 : section-based lead (kalimat awal BAB I, III, IV bergiliran, sepanjang median abstrak latih)
  S1 : IndoBART-v2 tanpa fine-tuning   (checkpoint asli dari Hugging Face)
  S2 : IndoBART-v2 hasil fine-tuning   (checkpoint/terbaik dari langkah 04)
Ketiganya memakai teks sumber yang sama; S1 & S2 memakai parameter decoding yang sama.

Hasil disimpan SETIAP KALI satu skenario selesai, sehingga bila skenario berikutnya gagal,
skenario yang sudah selesai tidak hilang.

Keluaran: hasil/prediksi_uji.csv  (doc_id, tahun, abstrak_final, S0, S1, S2)
Jalankan: python langkah_05_prediksi.py [--skenario S0 S1 S2]
          python langkah_05_prediksi.py --seed 43     (hanya S2 dari checkpoint/seed_43; S0 & S1
                                                        disalin dari hasil/prediksi_uji.csv karena
                                                        keduanya tidak dipengaruhi seed)
"""
from __future__ import annotations

import argparse

import pandas as pd
import torch

import config as C
from src.model import bangkitkan, baca_dataset, muat_model
from src.teks_sumber import section_based_lead
from src.tokenizer_indobart import IndoBARTTokenizer
from src.utils import baca_json, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skenario", nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=C.SEED_LATIH)
    args = ap.parse_args()
    seed = args.seed
    CKPT, OUT = C.dir_seed(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    utama = seed == C.SEED_LATIH
    skenario = args.skenario or (["S0", "S1", "S2"] if utama else ["S2"])
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    stat = baca_json(C.PROCESSED_DIR / "statistik_panjang.json")
    uji = baca_dataset("uji")
    path = OUT / "prediksi_uji.csv"
    if path.exists():
        df = pd.read_csv(path, encoding="utf-8")
    elif not utama and (C.OUT_DIR / "prediksi_uji.csv").exists():
        df = pd.read_csv(C.OUT_DIR / "prediksi_uji.csv", encoding="utf-8").drop(columns=["S2"], errors="ignore")
    else:
        df = pd.DataFrame({"doc_id": [r["doc_id"] for r in uji], "tahun": [r["tahun"] for r in uji],
                           "abstrak_final": [r["abstrak"] for r in uji]})
    assert list(df["doc_id"]) == [r["doc_id"] for r in uji], \
        "Data uji berubah sejak prediksi sebelumnya (langkah 03 dijalankan ulang?). Hapus hasil/prediksi_uji.csv."
    # acuan & tahun selalu dari dataset terbaru (abstrak final bisa dibersihkan ulang)
    df["abstrak_final"] = [r["abstrak"] for r in uji]
    df["tahun"] = [r["tahun"] for r in uji]
    sumber = [r["teks_sumber"] for r in uji]

    def simpan():
        df.to_csv(path, index=False, encoding="utf-8")

    if "S0" in skenario:
        m = stat["median_kata_abstrak_latih"]
        df["S0"] = [section_based_lead(r["kalimat_bab1"], r["kalimat_bab3"], r["kalimat_bab4"], m) for r in uji]
        simpan(); print("S0 selesai (tersimpan)")

    tok = None
    for kode, path_model in (("S1", C.MODEL_NAME), ("S2", str(CKPT / "terbaik"))):
        if kode not in skenario:
            continue
        tok = tok or IndoBARTTokenizer.from_pretrained()
        model = muat_model(path_model, device)
        df[kode] = bangkitkan(model, tok, sumber, stat, device)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        simpan(); print(f"{kode} selesai (tersimpan)")

    print(f"Tersimpan: {path}")


if __name__ == "__main__":
    main()
