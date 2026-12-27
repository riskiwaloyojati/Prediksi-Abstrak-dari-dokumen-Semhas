"""
Jejak per berkas: menggabungkan semua log menjadi hasil/daftar_eksklusi.csv
(satu baris per PDF semhas dan PDF final, dengan status akhir dan alasannya).
"""
from __future__ import annotations

import pandas as pd

import config as C


def _baca(path):
    return pd.read_csv(path, dtype=str, encoding="utf-8").fillna("") if path.exists() else pd.DataFrame()


def buat_daftar_eksklusi() -> pd.DataFrame:
    O = C.OUT_DIR
    logb, logc = _baca(O / "log_baca_pdf.csv"), _baca(O / "log_pencocokan.csv")
    loge, logr = _baca(O / "log_ekstraksi.csv"), _baca(O / "log_teks_rusak.csv")
    split = _baca(O / "split_dokumen.csv")
    split = dict(zip(split.get("doc_id", []), split.get("split", [])))
    eks = dict(zip(loge.get("doc_id", []), zip(loge.get("status", []), loge.get("alasan", []))))
    rus = {r["doc_id"]: r for _, r in logr.iterrows()} if len(logr) else {}
    f_p = O / "seleksi_03b_jumlah_dataset.json"
    import json as _json
    pangkas = {p["doc_id"]: p["alasan"] for p in _json.load(open(f_p, encoding="utf-8"))["dikeluarkan"]} if f_p.exists() else {}

    baris = []
    for _, c in logc.iterrows():
        d = c["doc_id"]
        status, tahap, alasan = "dikeluarkan", "pencocokan", c.get("alasan", "")
        if c["status"] == "cocok":
            st_e, al_e = eks.get(d, ("", ""))
            if st_e == "dikeluarkan":
                tahap, alasan = "prapemrosesan", al_e
            elif d in rus and rus[d].get("keluarkan", "False") == "True":
                tahap, alasan = "teks rusak", "teks rusak akibat encoding font PDF: " + rus[d].get("contoh", "")[:80]
            elif d in pangkas:
                tahap, alasan = "jumlah dataset", pangkas[d]
            elif d in split:
                status, tahap, alasan = "masuk dataset", "", ""
            elif not st_e:
                tahap, alasan = "prapemrosesan", "belum diekstraksi (jalankan langkah 02)"
            else:
                tahap, alasan = "dataset", "tidak ditemukan di dataset (cek log)"
        r_flag = rus.get(d, {})
        baris.append({
            "jenis": "semhas", "file": c.get("file_pdf", ""), "doc_id": d, "status": status,
            "tahap": tahap, "alasan": alasan, "split": split.get(d, ""),
            "pasangan_final": c.get("url", ""), "status_pencocokan": c["status"],
            "terdeteksi_teks_rusak": r_flag.get("rusak_akhir", "") if len(r_flag) else "",
        })

    dipakai = set(logc.loc[logc.get("status", pd.Series(dtype=str)) == "cocok", "url"]) if "url" in logc else set()
    for _, b in logb[logb.get("jenis", pd.Series(dtype=str)) == "final"].iterrows() if len(logb) else []:
        f = b["file"]
        if f in dipakai:
            st, al = "berpasangan", ""
        elif "abstrak" in b["status"]:
            st, al = "tidak dipakai", "halaman abstrak tidak ditemukan"
        elif b["status"].startswith("gagal"):
            st, al = "tidak dipakai", b["status"]
        else:
            st, al = "tidak dipakai", "tidak berpasangan dengan dokumen seminar hasil (atau pasangannya dikeluarkan)"
        baris.append({"jenis": "final", "file": f, "doc_id": "", "status": st, "tahap": "", "alasan": al,
                      "split": "", "pasangan_final": "", "status_pencocokan": "", "terdeteksi_teks_rusak": ""})

    t = pd.DataFrame(baris)
    if len(t):
        t.to_csv(O / "daftar_eksklusi.csv", index=False, encoding="utf-8")
        print("Daftar eksklusi:\n", t.groupby(["jenis", "status"]).size().to_string())
    return t
