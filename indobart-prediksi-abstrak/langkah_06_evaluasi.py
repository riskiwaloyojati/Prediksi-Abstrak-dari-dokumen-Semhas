"""
LANGKAH 06 — Evaluasi & perbandingan skenario (Subbab 3.7, Gambar 3.8, Persamaan 3.1–3.3).

  - F1 ROUGE-1/2/L (rouge-score, tanpa stemming, huruf kecil)
  - F1 BERTScore (bert-base-multilingual-cased, tanpa baseline rescaling, lapisan bawaan)
  - semua skor skala 0–100
  - ringkasan: rerata, median, simpangan baku, sebaran (min, Q1, Q3, maks)
  - U>, U<, U= untuk S2 vs S1 (pembanding utama) dan S2 vs S0 (konteks)

Keluaran (hasil/)
  skor_per_dokumen.csv          : skor tiap dokumen × skenario × metrik
  tabel_ringkasan_skor.csv      : rerata/median/SB/sebaran per skenario & metrik
  tabel_persentase_dokumen.csv  : U>, U<, U=, selisih rerata & median
  tabel_panjang_keluaran.csv    : panjang abstrak prediksi (kata) & % n-gram baru terhadap teks sumber
  contoh_kualitatif.csv         : dokumen dengan ROUGE-L S2 tertinggi, median, terendah
  gambar_boxplot_skor.png
  info_bertscore.json
  RINGKASAN_BAB4.md             : seluruh tabel (termasuk seleksi data, teks rusak, pelatihan) dalam satu berkas

Jalankan: python langkah_06_evaluasi.py              (seed utama -> hasil/)
          python langkah_06_evaluasi.py --seed 43    (-> hasil/seed_43/; skor S0 & S1 diambil dari
                                                      hasil/skor_per_dokumen.csv karena tidak dipengaruhi seed)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

import config as C
from src.metrik import persentase_unggul, proporsi_ngram_baru, ringkas, skor_bertscore, skor_rouge
from src.model import baca_dataset
from src.utils import simpan_json

SKENARIO = ["S0", "S1", "S2"]
METRIK = ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=C.SEED_LATIH)
    args = ap.parse_args()
    _, OUT = C.dir_seed(args.seed)
    utama = args.seed == C.SEED_LATIH
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pred = pd.read_csv(OUT / "prediksi_uji.csv", encoding="utf-8").fillna("")
    # Acuan SELALU diambil dari dataset terbaru (data/processed/dataset.jsonl), bukan dari kolom
    # abstrak_final di prediksi_uji.csv yang bisa tertinggal bila abstrak final dibersihkan ulang.
    uji = {r["doc_id"]: r for r in baca_dataset("uji")}
    assert set(pred["doc_id"]) == set(uji), \
        "Data uji di prediksi_uji.csv berbeda dengan dataset. Jalankan ulang langkah 05."
    beda = int((pred["abstrak_final"] != pred["doc_id"].map(lambda d: uji[d]["abstrak"])).sum())
    if beda:
        print(f"[i] {beda} abstrak acuan di prediksi_uji.csv diperbarui dari dataset terbaru.")
    pred["abstrak_final"] = pred["doc_id"].map(lambda d: uji[d]["abstrak"])
    pred.to_csv(OUT / "prediksi_uji.csv", index=False, encoding="utf-8")
    acuan = pred["abstrak_final"].tolist()

    skor = []
    info_bs = None
    lama = C.OUT_DIR / "skor_per_dokumen.csv"
    hitung = SKENARIO
    if not utama and lama.exists():   # S0 & S1 identik antar-seed -> pakai ulang
        s01 = pd.read_csv(lama, encoding="utf-8")
        s01 = s01[s01.skenario.isin(["S0", "S1"])]
        if set(s01.doc_id) == set(pred.doc_id):
            skor.append(s01); hitung = ["S2"]
    for s in hitung:
        r = skor_rouge(pred[s].tolist(), acuan)
        b, info_bs = skor_bertscore(pred[s].tolist(), acuan, device)
        r["BERTScore"] = b.values
        r.insert(0, "skenario", s)
        r.insert(0, "doc_id", pred["doc_id"].values)
        skor.append(r)
    skor = pd.concat(skor, ignore_index=True)
    skor.to_csv(OUT / "skor_per_dokumen.csv", index=False, encoding="utf-8")
    simpan_json(info_bs, OUT / "info_bertscore.json")

    # ---------------------------------------------- ringkasan per skenario
    ring = pd.concat({s: ringkas(skor[skor.skenario == s][METRIK]) for s in SKENARIO}, names=["skenario", "metrik"])
    ring = ring.round(2)
    ring.to_csv(OUT / "tabel_ringkasan_skor.csv")

    # ---------------------------------------------- Persamaan 3.1–3.3
    lebar = skor.pivot(index="doc_id", columns="skenario", values=METRIK)
    baris = []
    for pembanding, peran in (("S1", "pembanding utama"), ("S0", "pembanding tambahan")):
        for m in METRIK:
            u = persentase_unggul(lebar[(m, "S2")], lebar[(m, pembanding)])
            baris.append({"perbandingan": f"S2 vs {pembanding}", "peran": peran, "metrik": m, **u})
    tab_u = pd.DataFrame(baris).round(2)
    tab_u.to_csv(OUT / "tabel_persentase_dokumen.csv", index=False)

    # ---------------------------------------------- panjang & kebaruan keluaran
    uji = {r["doc_id"]: r for r in baca_dataset("uji")}
    sumber = pred["doc_id"].map(lambda d: uji[d]["teks_sumber"])
    pk = {}
    for s in SKENARIO + ["abstrak_final"]:
        teks = pred[s]
        pk[s] = {"rerata_kata": teks.str.split().str.len().mean(),
                 "median_kata": teks.str.split().str.len().median(),
                 "%_unigram_baru_vs_sumber": np.nanmean([proporsi_ngram_baru(t, x, 1) for t, x in zip(teks, sumber)]),
                 "%_bigram_baru_vs_sumber": np.nanmean([proporsi_ngram_baru(t, x, 2) for t, x in zip(teks, sumber)]),
                 "%_trigram_baru_vs_sumber": np.nanmean([proporsi_ngram_baru(t, x, 3) for t, x in zip(teks, sumber)])}
    pd.DataFrame(pk).T.round(2).rename_axis("keluaran").to_csv(OUT / "tabel_panjang_keluaran.csv")

    # ---------------------------------------------- contoh kualitatif
    rl = lebar[("ROUGE-L", "S2")].sort_values()
    pilih = {"terendah": rl.index[0], "median": rl.index[len(rl) // 2], "tertinggi": rl.index[-1]}
    contoh = []
    for label, d in pilih.items():
        p = pred[pred.doc_id == d].iloc[0]
        contoh.append({"kategori": label, "doc_id": d,
                       **{f"ROUGE-L {s}": round(lebar.loc[d, ("ROUGE-L", s)], 2) for s in SKENARIO},
                       "abstrak_final": p["abstrak_final"], "S0": p["S0"], "S1": p["S1"], "S2": p["S2"]})
    pd.DataFrame(contoh).to_csv(OUT / "contoh_kualitatif.csv", index=False, encoding="utf-8")

    gambar_boxplot(skor, OUT)
    tulis_ringkasan(ring, tab_u, info_bs, OUT, args.seed)
    print(ring.xs("rerata", axis=1).unstack(0)[SKENARIO])
    print(tab_u[["perbandingan", "metrik", "U>", "U<", "U=", "selisih_rerata"]])


def gambar_boxplot(skor, OUT=C.OUT_DIR):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8), sharey=False)
    for ax, m in zip(axes, METRIK):
        data = [skor[skor.skenario == s][m].values for s in SKENARIO]
        ax.boxplot(data, showmeans=True)
        ax.set_xticks([1, 2, 3], SKENARIO)
        ax.set_title(m); ax.grid(alpha=.3, axis="y")
    axes[0].set_ylabel("Skor F1 (0–100)")
    fig.tight_layout(); fig.savefig(OUT / "gambar_boxplot_skor.png", dpi=300)


def _md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=".2f")


def _json_md(path) -> str:
    d = json.loads(path.read_text(encoding="utf-8"))
    return _md(pd.DataFrame({"aspek": list(d), "nilai": [str(v) for v in d.values()]}))


def tulis_ringkasan(ring, tab_u, info_bs, OUT=C.OUT_DIR, seed=C.SEED_LATIH):
    O = C.OUT_DIR
    bagian = [f"# Ringkasan hasil eksperimen (bahan Bab IV) — seed pelatihan {seed}\n"]
    for judul, f in [("Seleksi: pembacaan PDF", O / "seleksi_00_baca_pdf.json"),
                     ("Seleksi: pencocokan", O / "seleksi_01_pencocokan.json"),
                     ("Seleksi: prapemrosesan", O / "seleksi_02_ekstraksi.json"),
                     ("Seleksi: teks rusak (encoding font PDF)", O / "seleksi_03_teks_rusak.json"),
                     ("Perbedaan versi semhas vs final", O / "ringkasan_perbedaan_versi.json"),
                     ("Pemakaian kuota teks sumber", O / "teks_sumber_ringkasan.json"),
                     ("Ringkasan pelatihan", OUT / "ringkasan_pelatihan.json"),
                     ("Lingkungan", OUT / "lingkungan.json")]:
        if f.exists():
            bagian += [f"\n## {judul}\n", _json_md(f)]
    for judul, f in [("Dokumen per tahun & split", O / "tabel_dokumen_per_tahun.csv"),
                     ("Panjang dokumen", O / "tabel_panjang.csv"),
                     ("Cakupan kata abstrak per bab", O / "tabel_cakupan_kata_per_bab.csv"),
                     ("N-gram baru abstrak final", O / "tabel_ngram_baru.csv")]:
        if f.exists():
            t = pd.read_csv(f, encoding="utf-8")
            t.columns = ["bagian" if c.startswith("Unnamed: 0") else "satuan" if c.startswith("Unnamed: 1") else c
                         for c in t.columns]
            bagian += [f"\n## {judul}\n", _md(t)]
    lp = OUT / "log_pelatihan.csv"
    if lp.exists():
        t = pd.read_csv(lp)
        t["learning_rate"] = t["learning_rate"].map(lambda v: f"{v:.2e}")
        bagian += ["\n## Log pelatihan\n", _md(t)]
    pk = OUT / "tabel_panjang_keluaran.csv"
    if pk.exists():
        bagian += ["\n## Panjang & kebaruan keluaran\n", _md(pd.read_csv(pk))]
    bagian += ["\n## Ringkasan skor per skenario\n", _md(ring.reset_index()),
               "\n## Persentase dokumen (Pers. 3.1–3.3)\n", _md(tab_u),
               "\n## BERTScore\n", _md(pd.DataFrame({"aspek": list(info_bs), "nilai": [str(v) for v in info_bs.values()]}))]
    if (O / "AUDIT.md").exists():
        bagian += ["\n---\nLihat juga hasil/AUDIT.md (pemeriksaan kualitas data & keluaran).\n"]
    (OUT / "RINGKASAN_BAB4.md").write_text("\n".join(bagian), encoding="utf-8")


if __name__ == "__main__":
    main()
