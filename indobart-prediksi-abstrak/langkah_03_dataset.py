"""
LANGKAH 03 — Pembentukan dataset, teks sumber, pembagian data, karakteristik dataset
(Subbab 3.2.4, 3.2.5, 3.3.3).

Keluaran
  data/processed/dataset.jsonl          : satu baris per skripsi (teks sumber, abstrak, split, kalimat per bab)
  data/processed/statistik_panjang.json : P95 target, P5/P95 keluaran (token), median kata abstrak — dari DATA LATIH
  hasil/tabel_dokumen_per_tahun.csv     : jumlah dokumen per tahun × split
  hasil/tabel_panjang.csv               : panjang BAB I/III/IV, abstrak, teks sumber (kata & token)
  hasil/tabel_cakupan_kata_per_bab.csv  : % kata abstrak yang muncul di tiap bab (termasuk BAB II)
  hasil/tabel_ngram_baru.csv            : % n-gram baru abstrak terhadap teks sumber (Grusky et al., 2018)
  hasil/teks_sumber_ringkasan.json      : k, pemakaian kuota per bab, kasus pemotongan
  hasil/gambar_distribusi_panjang_abstrak.png
  hasil/log_teks_rusak.csv              : hasil deteksi teks rusak (encoding font PDF) per dokumen
  hasil/seleksi_03_teks_rusak.json      : jumlah dokumen terdeteksi / dikeluarkan
  hasil/split_dokumen.csv               : doc_id, tahun, split (jejak pembagian data untuk lampiran)
  hasil/daftar_eksklusi.csv             : satu baris per PDF (semhas & final): status akhir + alasan
  data/raw/koreksi_teks_rusak.csv       : dibuat/ditambah otomatis; isi kolom 'keputusan'
                                          (rusak / bukan_rusak) setelah verifikasi manual
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config as C
from src.jejak import buat_daftar_eksklusi
from src.metrik import proporsi_kata_muncul, proporsi_ngram_baru
from src.rusak import frekuensi_dokumen, periksa_dokumen
from src.teks import segmentasi_kalimat
from src.teks_sumber import bentuk_teks_sumber
from src.tokenizer_indobart import IndoBARTTokenizer
from src.utils import baca_json, set_seed, simpan_json


def bagi_data(df: pd.DataFrame) -> tuple[pd.Series, str]:
    """60:20:20 tingkat dokumen, seed 42, stratifikasi tahun."""
    _, p_val, p_uji = C.PROPORSI_SPLIT
    idx = df.index.to_numpy()
    try:
        sisa, uji = train_test_split(idx, test_size=p_uji, random_state=C.SEED_SPLIT, stratify=df["tahun"])
        latih, val = train_test_split(sisa, test_size=p_val / (1 - p_uji), random_state=C.SEED_SPLIT,
                                      stratify=df.loc[sisa, "tahun"])
        cara = "stratifikasi tahun"
    except ValueError as e:  # ada tahun dengan dokumen terlalu sedikit
        sisa, uji = train_test_split(idx, test_size=p_uji, random_state=C.SEED_SPLIT)
        latih, val = train_test_split(sisa, test_size=p_val / (1 - p_uji), random_state=C.SEED_SPLIT)
        cara = f"acak tanpa stratifikasi ({e})"
    split = pd.Series("latih", index=df.index)
    split[val], split[uji] = "validasi", "uji"
    return split, cara


JUMLAH_DATASET = getattr(C, "JUMLAH_DATASET", 300)   # target dataset (Subbab 3.2.1): tepat 300 -> 180/60/60


def pangkas_ke_target(df: pd.DataFrame, target: int = JUMLAH_DATASET) -> tuple[pd.DataFrame, list[dict]]:
    """Jika dokumen lolos seleksi > target, keluarkan kelebihannya SEBELUM pembagian data.
    Urutan pengeluaran: kemiripan BAB I/III/IV terendah terhadap skripsi final (hasil langkah 02b),
    yaitu dokumen yang batas babnya paling mungkin keliru saat dokumen seminar hasil dibentuk.
    Bila tabel kemiripan tidak ada, dipilih acak dengan seed pembagian data (42)."""
    lebih = len(df) - target
    if lebih <= 0:
        return df, []
    f = C.OUT_DIR / "tabel_perbedaan_versi.csv"
    if f.exists():
        v = pd.read_csv(f, encoding="utf-8")
        v["kemiripan_min"] = v[["kemiripan_bab1", "kemiripan_bab3", "kemiripan_bab4"]].min(axis=1)
        mp = dict(zip(v["doc_id"], v["kemiripan_min"]))
        urut = df.assign(kmin=df["doc_id"].map(mp).fillna(100.0)).sort_values(["kmin", "doc_id"])
        pilih = urut.head(lebih)
        catat = [{"doc_id": r.doc_id, "tahun": int(r.tahun), "kemiripan_min": float(r.kmin),
                  "alasan": "penyesuaian jumlah dataset ke 300: kemiripan bab terendah terhadap skripsi final"}
                 for r in pilih.itertuples()]
    else:
        pilih = df.sample(n=lebih, random_state=C.SEED_SPLIT)
        catat = [{"doc_id": d, "tahun": int(t), "kemiripan_min": None,
                  "alasan": "penyesuaian jumlah dataset ke 300: dipilih acak (seed 42)"}
                 for d, t in zip(pilih["doc_id"], pilih["tahun"])]
    return df[~df["doc_id"].isin(pilih["doc_id"])].reset_index(drop=True), catat


def periksa_teks_rusak(df: pd.DataFrame) -> pd.DataFrame:
    """Deteksi otomatis + koreksi manual. Mengembalikan log per dokumen (kolom 'keluarkan')."""
    korpus = [f"{r.teks_bab1} {r.teks_bab3} {r.teks_bab4} {r.abstrak}" for r in df.itertuples()]
    df_kata = frekuensi_dokumen(korpus)
    log = pd.DataFrame([{"doc_id": r["doc_id"], **periksa_dokumen(r, df_kata, segmentasi_kalimat)}
                        for r in df.to_dict(orient="records")])
    # berkas koreksi manual: dibuat/ditambah untuk dokumen yang ditandai otomatis
    kol = ["doc_id", "contoh", "keputusan", "catatan"]
    kor = (pd.read_csv(C.KOREKSI_TEKS_RUSAK_CSV, dtype=str, encoding="utf-8").fillna("")
           if C.KOREKSI_TEKS_RUSAK_CSV.exists() else pd.DataFrame(columns=kol))
    # baris yang belum diputuskan dan tidak lagi terdeteksi (mis. setelah aturan diperketat) dibuang;
    # baris yang sudah diisi keputusannya selalu dipertahankan
    terdeteksi = set(log.loc[log["rusak_otomatis"], "doc_id"])
    n_awal = len(kor)
    kor = kor[(kor["keputusan"].str.strip() != "") | kor["doc_id"].isin(terdeteksi)]
    baru = log[log["rusak_otomatis"] & ~log["doc_id"].isin(kor["doc_id"])]
    if len(baru) or len(kor) != n_awal:
        kor = pd.concat([kor, baru.assign(keputusan="", catatan="")[kol]], ignore_index=True)
        kor.to_csv(C.KOREKSI_TEKS_RUSAK_CSV, index=False, encoding="utf-8")
        print(f"[!] {len(baru)} dokumen ditandai teks rusak -> verifikasi lalu isi 'keputusan' "
              f"(rusak / bukan_rusak) di {C.KOREKSI_TEKS_RUSAK_CSV}")
    putusan = dict(zip(kor["doc_id"], kor["keputusan"].str.lower().str.strip()))
    log["keputusan_manual"] = log["doc_id"].map(putusan).fillna("")
    log["rusak_akhir"] = log.apply(lambda r: r["keputusan_manual"] == "rusak" or
                                   (r["rusak_otomatis"] and r["keputusan_manual"] != "bukan_rusak"), axis=1)
    log["keluarkan"] = log["rusak_akhir"] & C.KELUARKAN_TEKS_RUSAK
    return log


def deskripsi(s: pd.Series) -> dict:
    return {"rerata": s.mean(), "median": s.median(), "simpangan_baku": s.std(), "min": s.min(), "maks": s.max()}


def main():
    set_seed(C.SEED_SPLIT)
    tok = IndoBARTTokenizer.from_pretrained()
    pas = pd.read_csv(C.PROCESSED_DIR / "pasangan.csv", dtype={"nim": str}, encoding="utf-8")
    data = []
    for _, r in pas.iterrows():
        f = C.INTERIM_DIR / f"{r['doc_id']}.json"
        if not f.exists():
            continue  # dikeluarkan pada langkah 02
        d = baca_json(f)
        ts = bentuk_teks_sumber(d["kalimat_bab1"], d["kalimat_bab3"], d["kalimat_bab4"], tok)
        data.append({"doc_id": r["doc_id"], "tahun": int(r["tahun"]), "abstrak": r["abstrak"],
                     **ts, "teks_bab1": d["teks_bab1"], "teks_bab2": d["teks_bab2"],
                     "teks_bab3": d["teks_bab3"], "teks_bab4": d["teks_bab4"]})
    df = pd.DataFrame(data)

    # ------------------------------------------------ teks rusak (encoding font PDF)
    log_rusak = periksa_teks_rusak(df)
    keluar = set(log_rusak.loc[log_rusak["keluarkan"], "doc_id"])
    if keluar:  # dikeluarkan SEBELUM pembagian data
        df = df[~df["doc_id"].isin(keluar)].reset_index(drop=True)
    n_sebelum = len(df)
    df, pangkas = pangkas_ke_target(df)   # tepat 300 dokumen sebelum pembagian 60:20:20
    simpan_json({"dokumen_lolos_seleksi": n_sebelum, "target": JUMLAH_DATASET,
                 "dikeluarkan": pangkas, "dataset_akhir": len(df)}, C.OUT_DIR / "seleksi_03b_jumlah_dataset.json")
    print("Penyesuaian jumlah dataset:", n_sebelum, "->", len(df), [p["doc_id"] for p in pangkas])
    df["split"], cara_split = bagi_data(df)
    log_rusak["split"] = log_rusak["doc_id"].map(dict(zip(df["doc_id"], df["split"]))).fillna("dikeluarkan")
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_rusak.to_csv(C.OUT_DIR / "log_teks_rusak.csv", index=False, encoding="utf-8")
    ringkas_rusak = {
        "saklar_KELUARKAN_TEKS_RUSAK": C.KELUARKAN_TEKS_RUSAK,
        "dokumen_diperiksa": len(log_rusak),
        "terdeteksi_otomatis": int(log_rusak["rusak_otomatis"].sum()),
        "rusak_setelah_koreksi_manual": int(log_rusak["rusak_akhir"].sum()),
        "belum_diverifikasi_manual": int((log_rusak["rusak_otomatis"] & (log_rusak["keputusan_manual"] == "")).sum()),
        "teks_sumber_memuat_kalimat_rusak": int((log_rusak["teks_sumber_kalimat_rusak"] > 0).sum()),
        "abstrak_final_memuat_kalimat_rusak": int((log_rusak["abstrak_kalimat_rusak"] > 0).sum()),
        "dikeluarkan": len(keluar),
        "rusak_per_split_(jika_tidak_dikeluarkan)": log_rusak[log_rusak["rusak_akhir"]]["split"].value_counts().to_dict(),
        "dataset_akhir": len(df),
    }
    simpan_json(ringkas_rusak, C.OUT_DIR / "seleksi_03_teks_rusak.json")
    print("Teks rusak:", ringkas_rusak)
    df[["doc_id", "tahun", "split"]].to_csv(C.OUT_DIR / "split_dokumen.csv", index=False, encoding="utf-8")

    # ------------------------------------------------ panjang (kata & token)
    for b in ("bab1", "bab3", "bab4"):
        df[f"kata_{b}"] = df[f"teks_{b}"].str.split().str.len()
        df[f"token_penuh_{b}"] = df[f"teks_{b}"].map(tok.jumlah_token)
    df["kata_abstrak"] = df["abstrak"].str.split().str.len()
    df["token_abstrak"] = df["abstrak"].map(tok.jumlah_token)
    df["kata_teks_sumber"] = df["teks_sumber"].str.split().str.len()

    latih = df[df["split"] == "latih"]
    stat = {
        "panjang_target_maks_token": int(np.ceil(np.percentile(latih["token_abstrak"], C.PERSENTIL_TARGET))),
        "keluaran_min_token": int(np.floor(np.percentile(latih["token_abstrak"], C.PERSENTIL_KELUARAN_MIN))),
        "keluaran_maks_token": int(np.ceil(np.percentile(latih["token_abstrak"], C.PERSENTIL_KELUARAN_MAX))),
        "median_kata_abstrak_latih": float(latih["kata_abstrak"].median()),
        "k_token_khusus": tok.k, "cara_split": cara_split,
    }
    simpan_json(stat, C.PROCESSED_DIR / "statistik_panjang.json")

    # ------------------------------------------------ simpan dataset
    with open(C.PROCESSED_DIR / "dataset.jsonl", "w", encoding="utf-8") as f:
        for rec in df.to_dict(orient="records"):
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    # ------------------------------------------------ tabel karakteristik (Bab IV)
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.crosstab(df["tahun"], df["split"], margins=True, margins_name="Jumlah")[
        ["latih", "validasi", "uji", "Jumlah"]].to_csv(C.OUT_DIR / "tabel_dokumen_per_tahun.csv")

    panjang = {}
    for nama, kol_kata, kol_tok in [("BAB I", "kata_bab1", "token_penuh_bab1"),
                                    ("BAB III", "kata_bab3", "token_penuh_bab3"),
                                    ("BAB IV", "kata_bab4", "token_penuh_bab4"),
                                    ("Abstrak final", "kata_abstrak", "token_abstrak")]:
        for satuan, kol in (("kata", kol_kata), ("token", kol_tok)):
            panjang[(nama, satuan)] = deskripsi(df[kol])
    panjang[("Teks sumber", "kata")] = deskripsi(df["kata_teks_sumber"])
    panjang[("Teks sumber", "token")] = deskripsi(df["token_total_dengan_khusus"])
    pd.DataFrame(panjang).T.round(1).to_csv(C.OUT_DIR / "tabel_panjang.csv")

    cakupan = pd.DataFrame({
        "BAB I": [proporsi_kata_muncul(a, t) for a, t in zip(df["abstrak"], df["teks_bab1"])],
        "BAB II": [proporsi_kata_muncul(a, t) for a, t in zip(df["abstrak"], df["teks_bab2"])],
        "BAB III": [proporsi_kata_muncul(a, t) for a, t in zip(df["abstrak"], df["teks_bab3"])],
        "BAB IV": [proporsi_kata_muncul(a, t) for a, t in zip(df["abstrak"], df["teks_bab4"])],
        "BAB I+III+IV (penuh)": [proporsi_kata_muncul(a, f"{x} {y} {z}") for a, x, y, z in
                                 zip(df["abstrak"], df["teks_bab1"], df["teks_bab3"], df["teks_bab4"])],
        "Teks sumber (512 token)": [proporsi_kata_muncul(a, t) for a, t in zip(df["abstrak"], df["teks_sumber"])],
    })
    cakupan.describe().T[["mean", "50%", "std", "min", "max"]].rename(
        columns={"mean": "rerata", "50%": "median", "std": "simpangan_baku"}).round(2).to_csv(
        C.OUT_DIR / "tabel_cakupan_kata_per_bab.csv")

    ngram = {}
    for n in (1, 2, 3, 4):
        ngram[f"{n}-gram"] = {
            "terhadap teks sumber (512 token)": np.nanmean([proporsi_ngram_baru(a, t, n) for a, t in zip(df["abstrak"], df["teks_sumber"])]),
            "terhadap BAB I+III+IV penuh": np.nanmean([proporsi_ngram_baru(a, f"{x} {y} {z}", n) for a, x, y, z in
                                                       zip(df["abstrak"], df["teks_bab1"], df["teks_bab3"], df["teks_bab4"])]),
        }
    pd.DataFrame(ngram).T.round(2).to_csv(C.OUT_DIR / "tabel_ngram_baru.csv")

    ringkas_ts = {
        "k": tok.k, "batas_token_teks_sumber_tanpa_khusus": C.MAX_SOURCE_LEN - tok.k,
        "rerata_token": {b: float(df[f"token_{b}"].mean()) for b in ("bab1", "bab3", "bab4")},
        "rerata_kuota_bab1": float(df["kuota_bab1"].mean()),
        "persen_dokumen_bab4_lebih_pendek_dari_kuota": float(df["habis_bab4"].mean() * 100),
        "persen_dokumen_bab3_lebih_pendek_dari_kuota": float(df["habis_bab3"].mean() * 100),
        "dokumen_kalimat_pertama_dipotong": {b: int(df[f"dipotong_{b}"].sum()) for b in ("bab1", "bab3", "bab4")},
        "rerata_token_total_dengan_khusus": float(df["token_total_dengan_khusus"].mean()),
        "maks_token_total_dengan_khusus": int(df["token_total_dengan_khusus"].max()),
    }
    simpan_json(ringkas_ts, C.OUT_DIR / "teks_sumber_ringkasan.json")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["token_abstrak"], bins=25, color="#4C72B0", edgecolor="white")
    for p, ls in ((stat["keluaran_min_token"], ":"), (stat["keluaran_maks_token"], "--")):
        ax.axvline(p, color="black", ls=ls)
    ax.set_xlabel("Panjang abstrak final (token IndoBART-v2)")
    ax.set_ylabel("Jumlah dokumen")
    ax.set_title("Distribusi panjang abstrak final (garis: P5 dan P95 data latih)")
    fig.tight_layout()
    fig.savefig(C.OUT_DIR / "gambar_distribusi_panjang_abstrak.png", dpi=300)

    buat_daftar_eksklusi()
    print(f"Dataset: {len(df)} dokumen | split: {df['split'].value_counts().to_dict()} | {cara_split}")
    print(json.dumps(stat, indent=2))


if __name__ == "__main__":
    main()
