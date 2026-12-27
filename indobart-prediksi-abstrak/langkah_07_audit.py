"""
LANGKAH 07 — Audit kualitas data, teks sumber, pelatihan, dan keluaran (tanpa melatih ulang).

Dijalankan kapan saja setelah langkah 03 (bagian keluaran diperiksa bila langkah 05–06 sudah ada).
Tidak mengubah data atau hasil; hanya memeriksa dan mencatat.

Keluaran (hasil/)
  AUDIT.md                     : ringkasan setiap pemeriksaan bertanda OK / PERIKSA / MASALAH + tindak lanjut
  audit_per_dokumen.csv        : satu baris per dokumen dataset dengan seluruh penanda
  audit_S2_kalah_S1.csv        : dokumen uji dengan ROUGE-L S2 < S1 beserta cirinya
  audit_skor_per_tahun.csv     : rerata skor per tahun skripsi × skenario
  cek_manual_deteksi_bab.csv   : lembar isian — sampel 10% hasil deteksi bab (isi kolom *_benar)
  cek_manual_abstrak.csv       : lembar isian — sampel abstrak final mentah vs bersih
  cek_manual_pasangan.csv      : lembar isian — pasangan cocok-nama + 5 kemiripan judul terendah
  (lembar isian tidak ditimpa bila sudah ada, agar isian Anda tidak hilang)

Jalankan: python langkah_07_audit.py
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

import config as C
from src.metrik import ngram
from src.rusak import frekuensi_dokumen, kalimat_rusak
from src.teks import kata, varian_nama
from src.utils import baca_json

O = C.OUT_DIR
HASIL = []          # (bagian, pemeriksaan, status, hasil, tindak lanjut)


def catat(bagian, nama, status, hasil, tindak=""):
    HASIL.append((bagian, nama, status, hasil, tindak))
    print(f"[{status:7s}] {bagian} | {nama}: {hasil}")


def baca_csv(path):
    return pd.read_csv(path, dtype=str, encoding="utf-8").fillna("") if path.exists() else None


def tokenizer_opsional():
    try:
        from src.tokenizer_indobart import IndoBARTTokenizer
        return IndoBARTTokenizer.from_pretrained()
    except Exception as e:
        print(f"[i] Tokenizer tidak tersedia ({e}); pemeriksaan berbasis token dilewati.")
        return None


def ada_frasa(teks: str, frasa: str) -> bool:
    pola = re.escape(frasa.strip()).replace(r"\ ", r"\s+")
    return bool(re.search(rf"(?<!\w){pola}(?!\w)", teks, flags=re.I))


def shingle(teks: str, n: int = 5) -> set:
    return set(ngram(kata(teks), n))



_FUNGSI = {"yang", "merupakan", "adalah", "dari", "dengan", "untuk", "ini", "pada", "dalam",
           "sebagai", "bahwa", "telah", "dapat", "akan", "oleh", "tersebut", "menjadi", "ke",
           "dan", "di", "karena", "serta", "sehingga", "bagi", "tidak", "sangat", "masih"}


def sisa_awal_abstrak(ab: str, raw: str) -> bool:
    """True bila abstrak bersih diawali penanda identitas/gelar, atau diawali salah satu dari
    3 baris sesudah baris "Kata kunci" yang berciri daftar kata kunci (memuat koma, tanpa kata
    fungsi kalimat) selama baris sebelumnya belum diakhiri titik. Pemeriksaan ini sengaja lebih
    longgar daripada aturan pembersihan agar sisa yang lolos tetap tertangkap."""
    if re.search(r"\b(Lc|M\.\s?[Kk]om|M\.\s?T\b|M\.\s?[Cc][Ss]|M\.\s?Sc|IP[MU]|Pembimbing|Skripsi\.)",
                 " ".join(ab.split()[:6])):
        return True
    m = re.search(r"\b(kata\s*-?\s*kunci|keywords?)\s*[:\-–]", raw, re.I)
    if not m or m.start() > 0.6 * len(raw):
        return False
    baris = [b.strip() for b in raw[m.end():].split("\n")]
    if len(baris) > 1 and not baris[0]:
        baris = baris[1:]
    ab = re.sub(r"\s+", " ", ab)
    for j in (1, 2, 3):
        if j >= len(baris) or not baris[j] or baris[j - 1].endswith("."):
            break
        l = re.sub(r"\s+", " ", baris[j])
        tanpa_fungsi = not (_FUNGSI & set(re.sub(r"[,;().]", " ", l.lower()).split()))
        n_berikut = len(baris[j + 1].split()) if j + 1 < len(baris) else 0
        pendek = len(l.split()) <= 4 and n_berikut >= 8
        if tanpa_fungsi and ("," in l or l.endswith(".") or pendek) and ab.startswith(l[:40]):
            return True
    return False

def main():
    rec = [json.loads(l) for l in open(C.PROCESSED_DIR / "dataset.jsonl", encoding="utf-8")]
    df = pd.DataFrame(rec)
    stat = baca_json(C.PROCESSED_DIR / "statistik_panjang.json")
    pas = baca_csv(C.PROCESSED_DIR / "pasangan.csv")
    logc = baca_csv(O / "log_pencocokan.csv")
    tok = tokenizer_opsional()
    per = pd.DataFrame({"doc_id": df["doc_id"], "split": df["split"], "tahun": df["tahun"]})

    # =========================================================== A. DATA
    # A1 duplikat antarbagian data (abstrak sangat mirip)
    sh = [shingle(a) for a in df["abstrak"]]
    pasang = []
    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            if not sh[i] or not sh[j]:
                continue
            jac = len(sh[i] & sh[j]) / len(sh[i] | sh[j])
            if jac >= 0.5:
                pasang.append((df.doc_id[i], df.split[i], df.doc_id[j], df.split[j], round(jac, 3)))
    lintas = [p for p in pasang if p[1] != p[3]]
    catat("A. Data", "Abstrak hampir sama di bagian data berbeda (Jaccard 5-gram ≥ 0,5)",
          "MASALAH" if lintas else "OK", f"{len(lintas)} pasangan lintas bagian; {len(pasang)} pasangan total",
          "Periksa apakah skripsi ganda; keluarkan salah satu" if lintas else "")
    if pasang:
        pd.DataFrame(pasang, columns=["doc_a", "split_a", "doc_b", "split_b", "jaccard"]).to_csv(
            O / "audit_duplikat.csv", index=False, encoding="utf-8")

    # A2/A3 pencocokan
    if logc is not None and "kemiripan_judul" in logc:
        ck = logc[logc.status == "cocok"].copy()
        ck["kemiripan_judul"] = pd.to_numeric(ck["kemiripan_judul"], errors="coerce")
        rendah = ck.nsmallest(5, "kemiripan_judul")
        nama = ck[ck.get("cara_cocok", "") == "nama"]
        catat("A. Data", "Pasangan dengan kemiripan judul terendah / cocok berdasarkan nama", "PERIKSA",
              f"terendah {rendah['kemiripan_judul'].min():.2f}; {len(nama)} pasangan cocok-nama",
              "Isi hasil/cek_manual_pasangan.csv")
        lembar = pd.concat([nama.assign(alasan_dicek="cocok berdasarkan nama"),
                            rendah.assign(alasan_dicek="kemiripan judul terendah")]).drop_duplicates("doc_id")
        tulis_lembar(lembar[["doc_id", "alasan_dicek", "nama", "nama_eth", "judul_semhas", "judul_final",
                             "kemiripan_judul"]].assign(pasangan_benar="", catatan=""), "cek_manual_pasangan.csv")

    # =========================================================== B. TEKS SUMBER
    ident = {}
    if pas is not None:
        for _, r in pas.iterrows():
            nm = [r["nama"], r["nim"]] + [p for p in r.get("pembimbing", "").split(";") if p]
            v = {x for n in nm for x in varian_nama(n) if len(str(x).split()) >= 2 or str(x).isdigit()}
            ident[r["doc_id"]] = sorted(v, key=len, reverse=True)
    bocor_ts, bocor_bab, bocor_abs = [], [], []
    for r in rec:
        idt = ident.get(r["doc_id"], [])
        bocor_ts.append(any(ada_frasa(r["teks_sumber"], x) for x in idt))
        bocor_abs.append(any(ada_frasa(r["abstrak"], x) for x in idt))
        bocor_bab.append(any(ada_frasa(r[f"teks_{b}"], x) for b in ("bab1", "bab3", "bab4") for x in idt))
    per["identitas_di_teks_sumber"], per["identitas_di_abstrak"], per["identitas_di_bab"] = bocor_ts, bocor_abs, bocor_bab
    n1, n2 = sum(bocor_ts) + sum(bocor_abs), sum(bocor_bab)
    catat("B. Teks sumber", "Sisa nama/NIM penulis atau pembimbing",
          "MASALAH" if n1 else ("PERIKSA" if n2 else "OK"),
          f"teks sumber {sum(bocor_ts)}, abstrak {sum(bocor_abs)}, bab penuh {n2} dokumen",
          "Perbaiki hapus_identitas lalu jalankan ulang 02–06" if n1 else "")

    # Sisa blok kata kunci / nama pembimbing di AWAL abstrak final, dan nomor halaman di AKHIR.
    # (Pemeriksaan di atas hanya mencari nama lengkap; potongan seperti "Imamudin, Lc, MA." atau
    #  "Machine." dari baris kata kunci yang terbungkus tidak tertangkap olehnya.)
    eth_a = baca_csv(C.ETHESES_CSV)
    if eth_a is not None and pas is not None:
        mentah = dict(zip(eth_a["url"], eth_a["abstrak"]))
        sisa_awal, sisa_akhir = {}, {}
        for _, r in pas.iterrows():
            ab = str(r["abstrak"]).strip()
            if sisa_awal_abstrak(ab, str(mentah.get(r["url"], ""))):
                sisa_awal[r["doc_id"]] = " ".join(ab.split()[:10])
            if re.search(r"\.\s+\d{1,3}\.?$|\.\s+\.$", ab):
                sisa_akhir[r["doc_id"]] = ab[-30:]
        per["sisa_kata_kunci_atau_gelar_di_awal_abstrak"] = per["doc_id"].isin(list(sisa_awal))
        per["sisa_nomor_halaman_di_akhir_abstrak"] = per["doc_id"].isin(list(sisa_akhir))
        n = len(sisa_awal) + len(sisa_akhir)
        catat("A. Data", "Sisa kata kunci/gelar pembimbing di awal abstrak final, nomor halaman di akhir",
              "MASALAH" if n else "OK",
              f"awal {len(sisa_awal)} dokumen, akhir {len(sisa_akhir)} dokumen"
              + (f"; contoh: {list(sisa_awal.values())[:2]}" if sisa_awal else ""),
              "Perbaiki bersihkan_abstrak lalu jalankan ulang 01, 03–08" if n else "")

    sisa = [bool(re.search(r"\b(abstrak|abstract|kata\s*kunci|keywords?)\b", t, re.I)) for t in df["teks_sumber"]]
    cak = [len(set(ngram(kata(a), 8)) & set(ngram(kata(t), 8))) / max(len(set(ngram(kata(a), 8))), 1) * 100
           for a, t in zip(df["abstrak"], df["teks_sumber"])]
    per["kata_abstrak/kata_kunci_di_teks_sumber"], per["%_8gram_abstrak_di_teks_sumber"] = sisa, np.round(cak, 1)
    tinggi = sum(c > 50 for c in cak)
    catat("B. Teks sumber", "Sisa draf abstrak di teks sumber",
          "MASALAH" if tinggi else ("PERIKSA" if any(sisa) else "OK"),
          f"{sum(sisa)} dokumen memuat kata 'abstrak/kata kunci'; {tinggi} dokumen >50% 8-gram abstrak ada di teks "
          f"sumber (median {np.median(cak):.1f}%)", "Periksa dokumen tersebut di audit_per_dokumen.csv" if tinggi else "")

    arab = [bool(re.search(r"[؀-ۿ]", t)) for t in df["teks_sumber"]]
    per["aksara_arab_di_teks_sumber"] = arab
    if tok is not None:
        unk = [100 * sum(i == tok.unk_id for i in tok.encode(t)) / max(len(tok.encode(t)), 1) for t in df["teks_sumber"]]
        per["%_token_unk"] = np.round(unk, 2)
        hasil_unk = f"; token <unk> rerata {np.mean(unk):.2f}%, {sum(u > 2 for u in unk)} dokumen > 2%"
    else:
        hasil_unk = ""
    catat("B. Teks sumber", "Aksara Arab / token tidak dikenal", "PERIKSA" if any(arab) else "OK",
          f"{sum(arab)} dokumen memuat aksara Arab di teks sumber{hasil_unk}")

    for b in ("bab1", "bab3", "bab4"):
        per[f"dipotong_{b}"] = df[f"dipotong_{b}"]
    per["bab3_lebih_pendek_dari_kuota"], per["bab4_lebih_pendek_dari_kuota"] = df["habis_bab3"], df["habis_bab4"]
    catat("B. Teks sumber", "Pemakaian kuota token", "OK",
          f"kalimat pertama dipotong: BAB I {int(df.dipotong_bab1.sum())}, BAB III {int(df.dipotong_bab3.sum())}, "
          f"BAB IV {int(df.dipotong_bab4.sum())}; BAB III < kuota {int(df.habis_bab3.sum())}, "
          f"BAB IV < kuota {int(df.habis_bab4.sum())} dokumen", "Laporkan di Subbab 4.1.1")

    ver = baca_csv(O / "tabel_perbedaan_versi.csv")
    if ver is not None:
        kol = [c for c in ver.columns if c.startswith("kemiripan_")]
        v = ver.copy()
        for c in kol:
            v[c] = pd.to_numeric(v[c], errors="coerce")
        beda = v[(v[kol] < 99.5).any(axis=1)]
        per["versi_semhas_berbeda_dari_final"] = per["doc_id"].isin(beda["doc_id"])
        catat("B. Teks sumber", "Dokumen semhas yang berbeda dari versi final", "PERIKSA" if len(beda) else "OK",
              f"{len(beda)} dokumen: " + ", ".join(beda["doc_id"].head(10)),
              "Bahas di 4.3.3 (satu-satunya data yang menguji 'naskah belum final')" if len(beda) else "")

    lr = baca_csv(O / "log_teks_rusak.csv")
    if lr is not None:
        per = per.merge(lr[["doc_id", "rusak_otomatis", "keputusan_manual", "rusak_akhir"]], on="doc_id", how="left")
        belum = int(((lr.rusak_otomatis == "True") & (lr.keputusan_manual == "")).sum())
        n_r = int((lr.rusak_akhir == "True").sum())
        st = "PERIKSA" if belum else ("MASALAH" if n_r and not C.KELUARKAN_TEKS_RUSAK else "OK")
        catat("B. Teks sumber", "Teks rusak akibat encoding font PDF", st,
              f"{int((lr.rusak_otomatis == 'True').sum())} terdeteksi otomatis, {belum} belum diverifikasi, "
              f"{n_r} rusak setelah koreksi; saklar KELUARKAN_TEKS_RUSAK={C.KELUARKAN_TEKS_RUSAK}",
              "Verifikasi di data/raw/koreksi_teks_rusak.csv; bila perlu set saklar True lalu jalankan ulang 03–06"
              if st != "OK" else "")

    # =========================================================== C. PELATIHAN
    if tok is not None or "token_abstrak" in df:
        ta = df["token_abstrak"] if "token_abstrak" in df else df["abstrak"].map(tok.jumlah_token)
        per["abstrak_melebihi_panjang_target"] = ta > stat["panjang_target_maks_token"]
        n_l = int(((ta > stat["panjang_target_maks_token"]) & (df.split == "latih")).sum())
        n_u = int(((ta > stat["keluaran_maks_token"]) & (df.split == "uji")).sum())
        catat("C. Pelatihan", "Abstrak target yang terpotong", "OK" if n_l <= 0.06 * (df.split == "latih").sum() else "PERIKSA",
              f"{n_l} abstrak latih > {stat['panjang_target_maks_token']} token (terpotong saat pelatihan); "
              f"{n_u} abstrak uji lebih panjang dari panjang keluaran maksimum", "Laporkan di Subbab 4.1.2")
    # jejak untuk hasil yang dilatih dengan versi kode sebelumnya
    import shutil
    from src.utils import hash_berkas
    berkas_ck = [p for p in (C.CKPT_DIR / "terbaik").glob("*") if p.suffix in (".safetensors", ".bin")] \
        if (C.CKPT_DIR / "terbaik").exists() else []
    if berkas_ck and not (O / "checkpoint_hash.json").exists():
        (O / "checkpoint_hash.json").write_text(json.dumps({p.name: hash_berkas(p) for p in berkas_ck}, indent=2))
    if not (O / "config_dipakai.py").exists():
        shutil.copy(C.ROOT / "config.py", O / "config_dipakai.py")
    for f in ("lingkungan.json", "tokenizer_cek.json", "checkpoint_hash.json", "config_dipakai.py", "split_dokumen.csv"):
        catat("C. Pelatihan", f"Jejak: {f}", "OK" if (O / f).exists() else "PERIKSA",
              "ada" if (O / f).exists() else "belum ada", "" if (O / f).exists() else "Jalankan langkah 03/04 versi terbaru")
    tc = O / "tokenizer_cek.json"
    if tc.exists():
        t = json.loads(tc.read_text(encoding="utf-8"))
        catat("C. Pelatihan", "ID token khusus cocok dengan config model", "OK" if t.get("cocok") else "MASALAH",
              f"k = {t.get('k')}, eos = {t.get('eos_id')}, [indonesian] = {t.get('lang_id([indonesian])')}")

    # =========================================================== D. KELUARAN
    pred = baca_csv(O / "prediksi_uji.csv")
    skor = baca_csv(O / "skor_per_dokumen.csv")
    if pred is not None:
        korpus = frekuensi_dokumen([f"{r['teks_bab1']} {r['teks_bab3']} {r['teks_bab4']} {r['abstrak']}" for r in rec])
        for s in [x for x in ("S1", "S2") if x in pred]:
            teks = pred[s]
            nk = teks.str.split().str.len()
            kosong = (nk < 20)
            ulang = teks.map(lambda t: bool(re.search(r"\b(\w{4,})\s+(?:dan|atau|serta|,)\s+\1\b", t, re.I)))
            bigram_ulang = teks.map(lambda t: (lambda g: (len(g) - len(set(g))) / max(len(g), 1) * 100)(ngram(kata(t), 2)))
            aneh = teks.map(lambda t: "<unk>" in t or any(kalimat_rusak(x, korpus) for x in re.split(r"(?<=[.!?])\s+", t)))
            if tok is not None:
                nt = teks.map(tok.jumlah_token)
                maks = nt >= stat["keluaran_maks_token"] - 1
                h_maks = f"{int(maks.sum())} mencapai panjang maksimum ({stat['keluaran_maks_token']} token); "
            else:
                maks, h_maks = pd.Series(False, index=teks.index), ""
            m = dict(zip(pred["doc_id"], zip(kosong, ulang, bigram_ulang.round(1), aneh, maks)))
            for i, nama in enumerate(["kosong", "frasa_berulang", "%_bigram_berulang", "teks_rusak/unk", "mencapai_maks"]):
                per[f"{s}_{nama}"] = per["doc_id"].map(lambda d: m.get(d, (None,) * 5)[i])
            st = "MASALAH" if kosong.any() else ("PERIKSA" if (ulang.any() or aneh.any() or maks.any()) else "OK")
            catat("D. Keluaran", f"Kesehatan keluaran {s}", st,
                  f"{h_maks}{int(ulang.sum())} memuat frasa berulang (mis. 'X dan X'); rerata bigram berulang "
                  f"{bigram_ulang.mean():.1f}%; {int(aneh.sum())} memuat teks rusak/<unk>; {int(kosong.sum())} kosong (<20 kata)",
                  "Bahas di 4.3.2" if st != "OK" else "")
    if skor is not None:
        sk = skor.copy()
        for c in ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore"]:
            sk[c] = pd.to_numeric(sk[c])
        lb = sk.pivot(index="doc_id", columns="skenario", values="ROUGE-L")
        per = per.merge(lb.add_prefix("ROUGE-L_").reset_index(), on="doc_id", how="left")
        kalah = lb[lb["S2"] < lb["S1"]].index
        per["S2_kalah_dari_S1_(ROUGE-L)"] = per["doc_id"].isin(kalah)
        k = per[per["S2_kalah_dari_S1_(ROUGE-L)"]]
        u = per[(per.split == "uji")]
        ciri = []
        for c in ["rusak_akhir", "bab4_lebih_pendek_dari_kuota", "aksara_arab_di_teks_sumber"]:
            if c in per:
                f = lambda x: (x.astype(str) == "True").mean() * 100
                ciri.append(f"{c}: {f(k[c]):.0f}% (kalah) vs {f(u[c]):.0f}% (semua uji)")
        catat("D. Keluaran", "Dokumen uji dengan ROUGE-L S2 < S1", "PERIKSA",
              f"{len(kalah)} dokumen; " + "; ".join(ciri), "Bahas pola kegagalan di 4.3.2")
        k.to_csv(O / "audit_S2_kalah_S1.csv", index=False, encoding="utf-8")
        sk["tahun"] = sk["doc_id"].map(dict(zip(df.doc_id, df.tahun)))
        pt = sk.groupby(["tahun", "skenario"])[["ROUGE-L", "BERTScore"]].mean().round(2).unstack("skenario")
        pt.columns = [f"{a}_{b}" for a, b in pt.columns]
        pt.insert(0, "n_dokumen_uji", sk[sk.skenario == "S2"].groupby("tahun").size())
        pt.reset_index().to_csv(O / "audit_skor_per_tahun.csv", index=False, encoding="utf-8")
        catat("D. Keluaran", "Skor per tahun skripsi", "OK",
              "; ".join(f"{t}: S2 ROUGE-L {r['ROUGE-L_S2']:.2f} (n={int(r['n_dokumen_uji'])})" for t, r in pt.iterrows()))
    ib = O / "info_bertscore.json"
    if ib.exists():
        d = json.loads(ib.read_text(encoding="utf-8"))
        n = d.get("acuan_melebihi_512_wordpiece", 0) + d.get("prediksi_melebihi_512_wordpiece", 0)
        catat("D. Keluaran", "Teks > 512 wordpiece mBERT (terpotong pada BERTScore)", "OK" if n == 0 else "PERIKSA",
              f"acuan {d.get('acuan_melebihi_512_wordpiece')}, prediksi {d.get('prediksi_melebihi_512_wordpiece', 'belum dihitung')}")

    # =========================================================== LEMBAR CEK MANUAL
    le = baca_csv(O / "log_ekstraksi.csv")
    if le is not None:
        ok = le[le.status == "ok"]
        s = ok.sample(n=max(1, round(0.1 * len(ok))), random_state=C.SEED_SPLIT) if len(ok) else ok
        kol = [c for c in s.columns if c.startswith(("awal_", "akhir_"))]
        tulis_lembar(s[["doc_id"] + kol].assign(bab1_benar="", bab3_benar="", bab4_benar="", catatan=""),
                     "cek_manual_deteksi_bab.csv")
        catat("A. Data", "Sampel deteksi bab diperiksa manual (Subbab 3.3.2)", "PERIKSA",
              f"{len(s)} dokumen sampel", "Isi hasil/cek_manual_deteksi_bab.csv (ya/tidak), laporkan di 4.1.1")
    eth = baca_csv(C.ETHESES_CSV)
    if eth is not None and pas is not None:
        mentah = dict(zip(eth["url"], eth["abstrak"]))
        sp = pas.sample(n=min(15, len(pas)), random_state=C.SEED_SPLIT)
        tulis_lembar(pd.DataFrame({"doc_id": sp["doc_id"], "abstrak_mentah": sp["url"].map(mentah),
                                   "abstrak_bersih": sp["abstrak"], "identitas_terbuang": "",
                                   "kata_kunci_terbuang": "", "utuh_tidak_terpotong": "", "catatan": ""}),
                     "cek_manual_abstrak.csv")
        catat("A. Data", "Sampel abstrak final hasil ekstraksi diperiksa manual", "PERIKSA",
              f"{len(sp)} abstrak sampel", "Isi hasil/cek_manual_abstrak.csv (ya/tidak)")

    # =========================================================== TULIS
    per.to_csv(O / "audit_per_dokumen.csv", index=False, encoding="utf-8")
    t = pd.DataFrame(HASIL, columns=["bagian", "pemeriksaan", "status", "hasil", "tindak_lanjut"])
    ikon = {"OK": "OK", "PERIKSA": "PERIKSA", "MASALAH": "**MASALAH**"}
    t["status"] = t["status"].map(ikon)
    md = ["# Audit eksperimen\n",
          f"Jumlah: {sum(s == 'OK' for _, _, s, _, _ in HASIL)} OK, "
          f"{sum(s == 'PERIKSA' for _, _, s, _, _ in HASIL)} PERIKSA, "
          f"{sum(s == 'MASALAH' for _, _, s, _, _ in HASIL)} MASALAH.\n",
          "OK = tidak perlu tindakan · PERIKSA = perlu dilihat/dilaporkan · MASALAH = perlu diperbaiki sebelum dilaporkan\n"]
    for b, g in t.groupby("bagian", sort=False):
        md += [f"\n## {b}\n", g.drop(columns="bagian").to_markdown(index=False)]
    md += ["\nRincian per dokumen: hasil/audit_per_dokumen.csv"]
    (O / "AUDIT.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nTersimpan: {O / 'AUDIT.md'} dan {O / 'audit_per_dokumen.csv'}")


def tulis_lembar(df: pd.DataFrame, nama: str):
    p = O / nama
    if p.exists():
        print(f"[i] {nama} sudah ada — tidak ditimpa (isian Anda aman).")
        return
    df.to_csv(p, index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
