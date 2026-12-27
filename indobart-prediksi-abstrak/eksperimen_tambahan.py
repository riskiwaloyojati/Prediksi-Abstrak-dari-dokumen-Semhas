"""
EKSPERIMEN TAMBAHAN (BUKAN bagian hasil utama).

Setiap varian adalah eksperimen BARU yang berdiri sendiri: dataset varian dibentuk ulang dari
data/processed/dataset.jsonl, S2 dilatih ulang dengan seed 42 dan konfigurasi Tabel 3.3, lalu
dinilai. Hasil lama baru dipakai pada langkah terakhir `bandingkan`.
  kontrol            : tanpa perlakuan (512 token) -> mengecek apakah pelatihan ulang memberi hasil
                       yang sama dengan S2 lama; menjadi pembanding yang adil bagi varian lain
  stopword           : stopword (daftar Sastrawi) dihapus dari teks sumber DAN abstrak
  stemming           : setiap kata di-stem dengan Sastrawi pada teks sumber DAN abstrak
  stopword_stemming  : keduanya (opsional)
  token1024          : teks sumber maksimum 1024 token (kuota BAB IV 512, BAB III 256, BAB I sisa)

KEAMANAN HASIL LAMA
  - Pelatihan varian hanya MEMBACA data/processed/dataset.jsonl dan statistik_panjang.json.
  - `evaluasi-ulang` dan `bandingkan` hanya MEMBACA prediksi lama (--prediksi-lama, bawaan
    hasil/prediksi_uji.csv).
  - Semua keluaran ditulis ke hasil_tambahan/<varian>/ dan checkpoint_tambahan/<varian>/.
    Penulisan ke hasil/, checkpoint/, data/ ditolak.
  - Varian yang sudah selesai tidak dijalankan ulang kecuali diberi --ulang.

PERINTAH
  python eksperimen_tambahan.py cek
  python eksperimen_tambahan.py latih --varian kontrol        (GPU; tambah --lanjut bila terputus)
  python eksperimen_tambahan.py latih --varian stopword
  python eksperimen_tambahan.py latih --varian stemming
  python eksperimen_tambahan.py latih --varian token1024
  python eksperimen_tambahan.py rekap                         (skor S2 semua varian)
  python eksperimen_tambahan.py bandingkan [--prediksi-lama PATH]   (dibandingkan dengan S0/S1/S2 lama)
  python eksperimen_tambahan.py evaluasi-ulang [--prediksi-lama PATH]  (tanpa pelatihan)
"""
from __future__ import annotations

# torch WAJIB dimuat sebelum numpy/pandas: di Windows, memuat numpy/pandas lebih dulu dapat membuat
# DLL torch (c10.dll) gagal diinisialisasi (WinError 1114).
try:
    import torch  # noqa: F401
except ImportError:
    torch = None

import argparse
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

OUT_ROOT = C.ROOT / "hasil_tambahan"
CKPT_ROOT = C.ROOT / "checkpoint_tambahan"
DILINDUNGI = [C.OUT_DIR.resolve(), C.CKPT_DIR.resolve(), C.DATA_DIR.resolve()]
VARIAN = {
    "stopword":          {"stopword": True,  "stem": False, "maks": 512,  "kuota4": 256, "kuota3": 128},
    "stemming":          {"stopword": False, "stem": True,  "maks": 512,  "kuota4": 256, "kuota3": 128},
    "stopword_stemming": {"stopword": True,  "stem": True,  "maks": 512,  "kuota4": 256, "kuota3": 128},
    "token1024":         {"stopword": False, "stem": False, "maks": 1024, "kuota4": 512, "kuota3": 256},
    "kontrol":           {"stopword": False, "stem": False, "maks": 512,  "kuota4": 256, "kuota3": 128},
}
METRIK = ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore"]
BATCH_GEN = C.BATCH_GENERASI   # dapat diperkecil dengan --batch-generasi 1 bila memori GPU habis


def aman(path: Path) -> Path:
    """Tolak penulisan ke folder hasil utama."""
    p = Path(path).resolve()
    for d in DILINDUNGI:
        if p == d or d in p.parents:
            sys.exit(f"[DIBATALKAN] {p} berada di folder hasil utama ({d}). Tidak ada yang ditulis.")
    return p


def simpan_json(obj, path):
    aman(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def simpan_csv(df, path, **kw):
    aman(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, encoding="utf-8", **kw)


# ---------------------------------------------------------------- transformasi teks
_RE_TOKEN = re.compile(r"\d+(?:[.,:]\d+)+|\w+(?:[-']\w+)*|[^\w\s]", re.UNICODE)
_STOP, _STEMMER, _CACHE = None, None, {}


def _sastrawi():
    global _STOP, _STEMMER
    if _STOP is None:
        try:
            from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
            from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        except ImportError:
            sys.exit("Pustaka Sastrawi belum terpasang. Jalankan:  pip install Sastrawi")
        _STOP = set(w.lower() for w in StopWordRemoverFactory().get_stop_words())
        _STEMMER = StemmerFactory().create_stemmer()
    return _STOP, _STEMMER


def _gabung(tokens: list[str]) -> str:
    out = ""
    for t in tokens:
        if out and (t[0].isalnum() or t in "(\"'") and not out.endswith(("(", '"')):
            out += " "
        out += t
    return out.strip()


def ubah(teks: str, stopword: bool, stem: bool) -> str:
    """Hapus stopword dan/atau stem per kata. Tanda baca & angka dipertahankan."""
    if not (stopword or stem):
        return teks
    stop, stemmer = _sastrawi()
    hasil = []
    for t in _RE_TOKEN.findall(teks):
        if t[0].isalpha() or t[0] == "_":
            low = t.lower()
            if stopword and low in stop:
                continue
            if stem:
                if low not in _CACHE:
                    _CACHE[low] = stemmer.stem(low) or low
                t = _CACHE[low]
        hasil.append(t)
    return _gabung(hasil)


# ---------------------------------------------------------------- teks sumber varian
def bentuk_sumber(d: dict, cfg: dict, tok) -> dict:
    """Sama dengan src.teks_sumber.bentuk_teks_sumber, tetapi kalimat ditransformasi setelah
    disaring dan batas/kuota token mengikuti varian."""
    from src.teks import segmentasi_kalimat
    from src.teks_sumber import _ambil_berurutan, saring_kalimat
    kal = {}
    for b in ("1", "3", "4"):
        k = saring_kalimat(segmentasi_kalimat(d[f"teks_bab{b}"]))
        k = [ubah(s, cfg["stopword"], cfg["stem"]) for s in k]
        kal[b] = [s for s in k if s.strip()]
    batas = cfg["maks"] - tok.k
    s4, t4, _ = _ambil_berurutan(kal["4"], cfg["kuota4"], tok)
    s3, t3, _ = _ambil_berurutan(kal["3"], cfg["kuota3"], tok)
    s1, t1, _ = _ambil_berurutan(kal["1"], batas - t4 - t3, tok)
    teks = " ".join(s1 + s3 + s4)
    while tok.jumlah_token(teks) > batas and s1:
        s1 = s1[:-1]; teks = " ".join(s1 + s3 + s4)
    return {"teks_sumber": teks, "kalimat_bab1": s1, "kalimat_bab3": s3, "kalimat_bab4": s4,
            "token_total_dengan_khusus": tok.jumlah_token(teks) + tok.k}


def baca_dataset_utama() -> list[dict]:
    return [json.loads(x) for x in open(C.PROCESSED_DIR / "dataset.jsonl", encoding="utf-8")]


def siapkan_data(varian: str, tok, OUT: Path) -> tuple[list[dict], dict]:
    cfg = VARIAN[varian]
    rec = []
    for d in baca_dataset_utama():
        ts = bentuk_sumber(d, cfg, tok)
        rec.append({"doc_id": d["doc_id"], "tahun": d["tahun"], "split": d["split"],
                    "abstrak_asli": d["abstrak"], "abstrak": ubah(d["abstrak"], cfg["stopword"], cfg["stem"]), **ts})
    stat = json.loads((C.PROCESSED_DIR / "statistik_panjang.json").read_text(encoding="utf-8"))
    if cfg["stopword"] or cfg["stem"]:
        # abstrak berubah panjang -> batas target/keluaran dihitung ulang dengan cara yang sama (P95/P5 data latih)
        tl = np.array([tok.jumlah_token(r["abstrak"]) for r in rec if r["split"] == "latih"])
        stat = {**stat,
                "panjang_target_maks_token": int(np.ceil(np.percentile(tl, C.PERSENTIL_TARGET))),
                "keluaran_min_token": int(np.floor(np.percentile(tl, C.PERSENTIL_KELUARAN_MIN))),
                "keluaran_maks_token": int(np.ceil(np.percentile(tl, C.PERSENTIL_KELUARAN_MAX)))}
    if cfg["stopword"]:
        stop, _ = _sastrawi()
        simpan_json({"jumlah": len(stop), "daftar": sorted(stop)}, OUT / "daftar_stopword.json")
    stat["maks_sumber_token"] = cfg["maks"]
    stat["varian"] = varian
    aman(OUT).mkdir(parents=True, exist_ok=True)
    with open(aman(OUT / "dataset.jsonl"), "w", encoding="utf-8") as f:
        for r in rec:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tt = pd.Series([r["token_total_dengan_khusus"] for r in rec])
    stat["token_teks_sumber"] = {"rerata": round(float(tt.mean()), 1), "median": float(tt.median()),
                                 "min": int(tt.min()), "maks": int(tt.max())}
    simpan_json(stat, OUT / "statistik_varian.json")
    return rec, stat


# ---------------------------------------------------------------- model (salinan logika utama, batas sumber variabel)
def buat_loader(rec, tok, maks_src, maks_tgt, batch, acak, seed):
    import torch
    from torch.utils.data import DataLoader, Dataset
    from src.model import buat_collate

    class DS(Dataset):
        def __len__(self): return len(rec)

        def __getitem__(self, i):
            r = rec[i]
            enc = tok.ids_encoder(tok.encode(r["teks_sumber"]), maks_src)
            dec, lab = tok.ids_decoder_dan_label(tok.encode(r["abstrak"]), maks_tgt)
            return enc, dec, lab
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(DS(), batch_size=batch, shuffle=acak, collate_fn=buat_collate(tok.pad_id),
                      generator=g if acak else None)


def bangkitkan_v(model, tok, sumber, stat, maks_src, device):
    import torch
    model.eval(); hasil = []
    with torch.no_grad():
        for i in range(0, len(sumber), BATCH_GEN):
            ids = [tok.ids_encoder(tok.encode(t), maks_src) for t in sumber[i:i + BATCH_GEN]]
            le = max(map(len, ids))
            x = torch.full((len(ids), le), tok.pad_id); m = torch.zeros_like(x)
            for j, e in enumerate(ids):
                x[j, :len(e)] = torch.tensor(e); m[j, :len(e)] = 1
            awal = torch.tensor([tok.awal_decoder] * len(ids), device=device)
            out = model.generate(
                input_ids=x.to(device), attention_mask=m.to(device), decoder_input_ids=awal,
                decoder_start_token_id=tok.lang_id, eos_token_id=tok.eos_id, pad_token_id=tok.pad_id,
                bos_token_id=tok.bos_id, forced_bos_token_id=None, forced_eos_token_id=None,
                num_beams=C.NUM_BEAMS, length_penalty=C.LENGTH_PENALTY,
                no_repeat_ngram_size=C.NO_REPEAT_NGRAM_SIZE, early_stopping=True,
                min_length=stat["keluaran_min_token"] + len(tok.awal_decoder),
                max_length=stat["keluaran_maks_token"] + len(tok.awal_decoder) + 1)
            hasil += [tok.decode(o) for o in out.tolist()]
    return hasil


def latih(varian: str, lanjut: bool, ulang: bool):
    import torch
    from src.metrik import rouge_l_rerata
    from src.model import muat_model, ukuran_kelompok
    from src.tokenizer_indobart import IndoBARTTokenizer
    from src.utils import info_lingkungan, set_seed

    OUT, CKPT = aman(OUT_ROOT / varian), aman(CKPT_ROOT / varian)
    if (OUT / "prediksi_uji.csv").exists() and not (ulang or lanjut):
        sys.exit(f"Varian {varian} sudah selesai ({OUT}). Pakai --ulang untuk menjalankan ulang varian ini saja.")
    cfg, seed = VARIAN[varian], C.SEED_LATIH
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"PyTorch {torch.__version__} | CUDA tersedia: {torch.cuda.is_available()}"
          + (f" | GPU: {torch.cuda.get_device_name(0)}" if device == "cuda" else ""))
    if device == "cpu":
        sys.exit("GPU (CUDA) tidak terdeteksi oleh PyTorch di Python/kernel ini. Pelatihan dihentikan agar tidak "
                 "berjalan sangat lambat di CPU. Pakai kernel/environment yang dulu dipakai untuk langkah_04.")
    print("Menyiapkan dataset varian (CPU, beberapa menit)...")
    tok = IndoBARTTokenizer.from_pretrained()
    rec, stat = siapkan_data(varian, tok, OUT)
    latih_, val, uji = ([r for r in rec if r["split"] == s] for s in ("latih", "validasi", "uji"))
    print(f"[{varian}] latih {len(latih_)}, validasi {len(val)}, uji {len(uji)} | "
          f"token teks sumber {stat['token_teks_sumber']} | target maks {stat['panjang_target_maks_token']}")

    print("Memuat model ke GPU...")
    model = muat_model(C.MODEL_NAME, device)
    pos = getattr(model.config, "max_position_embeddings", None)
    if pos is not None and cfg["maks"] > pos:
        sys.exit(f"max_position_embeddings model = {pos} < {cfg['maks']}; varian {varian} tidak dapat dijalankan.")
    gc = C.GRADIENT_CHECKPOINTING or cfg["maks"] > 512
    if gc:
        model.gradient_checkpointing_enable(); model.config.use_cache = False
    simpan_json({**info_lingkungan(), "varian": varian, "cfg": cfg, "seed_latih": seed,
                 "max_position_embeddings": pos, "gradient_checkpointing": gc}, OUT / "lingkungan.json")

    dl = buat_loader(latih_, tok, cfg["maks"], stat["panjang_target_maks_token"], C.BATCH_PER_STEP, True, seed)
    sumber_val, acuan_val = [r["teks_sumber"] for r in val], [r["abstrak"] for r in val]
    opt = torch.optim.Adam(model.parameters(), lr=C.LEARNING_RATE, betas=C.ADAM_BETAS, eps=C.ADAM_EPS)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=C.STEP_GAMMA)
    mulai, terbaik, patience, log = 1, -math.inf, 0, []
    st_path = CKPT / "terakhir.pt"
    CKPT.mkdir(parents=True, exist_ok=True)
    if lanjut and st_path.exists():
        s = torch.load(st_path, map_location=device, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        mulai, terbaik, patience, log = s["epoch"] + 1, s["terbaik"], s["patience"], s["log"]
        torch.set_rng_state(s["rng"])
        print(f"Melanjutkan dari epoch {s['epoch']}")
    for epoch in range(mulai, C.MAX_EPOCH + 1):
        if patience >= C.PATIENCE: break
        t0, lr_e = time.time(), opt.param_groups[0]["lr"]
        model.train(); opt.zero_grad(); jl, n = 0.0, len(dl)
        for i, b in enumerate(dl, start=1):
            b = {k: v.to(device) for k, v in b.items()}
            loss = model(**b).loss
            (loss / ukuran_kelompok(i, n, C.GRAD_ACCUM)).backward(); jl += loss.item()
            if i % C.GRAD_ACCUM == 0 or i == n:
                opt.step(); opt.zero_grad()
        sched.step()
        if gc: model.config.use_cache = True
        rl = rouge_l_rerata(bangkitkan_v(model, tok, sumber_val, stat, cfg["maks"], device), acuan_val)
        if gc: model.config.use_cache = False
        naik = rl > terbaik
        if naik:
            terbaik, patience = rl, 0; model.save_pretrained(CKPT / "terbaik")
        else:
            patience += 1
        log.append({"epoch": epoch, "learning_rate": lr_e, "loss_latih": jl / n, "rougeL_validasi": rl,
                    "checkpoint_disimpan": naik, "patience": patience, "detik": round(time.time() - t0, 1)})
        simpan_csv(pd.DataFrame(log), OUT / "log_pelatihan.csv", index=False)
        print(f"epoch {epoch} | loss {jl / n:.4f} | ROUGE-L val {rl:.2f} | patience {patience}")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "terbaik": terbaik, "patience": patience, "log": log,
                    "rng": torch.get_rng_state()}, aman(st_path))
    lg = pd.DataFrame(log); best = lg.loc[lg["rougeL_validasi"].idxmax()]
    simpan_json({"varian": varian, "epoch_dijalankan": int(lg["epoch"].max()), "epoch_terbaik": int(best["epoch"]),
                 "rougeL_validasi_terbaik": float(best["rougeL_validasi"]),
                 "total_menit": round(lg["detik"].sum() / 60, 1)}, OUT / "ringkasan_pelatihan.json")

    # ---------------- prediksi uji dengan checkpoint terbaik
    del model; torch.cuda.empty_cache() if device == "cuda" else None
    model = muat_model(str(CKPT / "terbaik"), device)
    pred = bangkitkan_v(model, tok, [r["teks_sumber"] for r in uji], stat, cfg["maks"], device)
    df = pd.DataFrame({"doc_id": [r["doc_id"] for r in uji], "tahun": [r["tahun"] for r in uji],
                       "abstrak_final_asli": [r["abstrak_asli"] for r in uji],
                       "abstrak_final_varian": [r["abstrak"] for r in uji], f"S2_{varian}": pred})
    simpan_csv(df, OUT / "prediksi_uji.csv", index=False)
    del model; torch.cuda.empty_cache() if device == "cuda" else None
    evaluasi_varian(varian, device)
    if (CKPT / "terakhir.pt").exists():
        (CKPT / "terakhir.pt").unlink()   # status lanjut tidak diperlukan lagi (milik varian ini saja)


# ---------------------------------------------------------------- evaluasi
def u_tabel(a: pd.Series, b: pd.Series) -> dict:
    from src.metrik import persentase_unggul
    u = persentase_unggul(a, b)
    return {k: round(v, 2) if isinstance(v, float) else v for k, v in u.items()}


def baca_csv_aman(path) -> pd.DataFrame:
    """Baca CSV teks panjang; jika parser C gagal, coba parser Python."""
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except Exception as e:
        print(f"[peringatan] {path} gagal dibaca parser C ({e}); mencoba parser Python")
        return pd.read_csv(path, encoding="utf-8-sig", engine="python")


def skor_lengkap(pred: list[str], acuan: list[str], doc_id, nama: str, device=None) -> pd.DataFrame:
    from src.metrik import skor_bertscore, skor_rouge
    r = skor_rouge(pred, acuan)
    r["BERTScore"] = skor_bertscore(pred, acuan, device)[0].values
    r.insert(0, "skenario", nama); r.insert(0, "doc_id", list(doc_id))
    return r


def evaluasi_varian(varian: str, device=None):
    """Hanya menilai S2 varian terhadap abstrak final varian. Tidak membaca hasil lama."""
    OUT = OUT_ROOT / varian
    df = baca_csv_aman(OUT / "prediksi_uji.csv")
    skor = skor_lengkap(df[f"S2_{varian}"].tolist(), df["abstrak_final_varian"].tolist(), df["doc_id"], f"S2_{varian}", device)
    simpan_csv(skor, OUT / "skor_per_dokumen.csv", index=False)
    rata = skor[METRIK].mean().round(2)
    simpan_csv(rata.to_frame(f"S2_{varian}").T.rename_axis("skenario"), OUT / "rerata_skor.csv")
    print(rata)


def bandingkan(prediksi_lama: Path):
    """Langkah terakhir: bandingkan setiap varian yang selesai dengan S0/S1/S2 lama, dengan dua acuan:
      A. acuan_asli  : abstrak final ASLI, sama untuk semua skenario (utama; sesuai Subbab 3.7)
      B. acuan_varian: abstrak final diberi perlakuan varian (stopword/stem), dan keluaran lama diberi
                       perlakuan yang sama (pelengkap; untuk varian token1024 A dan B identik)."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lama_all = baca_csv_aman(prediksi_lama).set_index("doc_id")
    semua = []
    for v, cfg in VARIAN.items():
        OUT = OUT_ROOT / v
        if not (OUT / "prediksi_uji.csv").exists():
            continue
        df = baca_csv_aman(OUT / "prediksi_uji.csv")
        lama = lama_all.loc[df.doc_id]
        pred_v = df[f"S2_{v}"].tolist()
        perlakuan = cfg["stopword"] or cfg["stem"]
        acuan_set = {"acuan_asli": (df["abstrak_final_asli"].tolist(), False)}
        if perlakuan:
            acuan_set["acuan_varian"] = (df["abstrak_final_varian"].tolist(), True)
        for nama_acuan, (acuan, ubah_lama) in acuan_set.items():
            skor = [skor_lengkap(pred_v, acuan, df["doc_id"], f"S2_{v}", device)]
            for s in ("S0", "S1", "S2"):
                pred = [ubah(t, cfg["stopword"], cfg["stem"]) if ubah_lama else t for t in lama[s]]
                skor.append(skor_lengkap(pred, acuan, df["doc_id"], f"{s} (lama)", device))
            skor = pd.concat(skor, ignore_index=True)
            simpan_csv(skor, OUT / f"skor_banding_{nama_acuan}.csv", index=False)
            rata = skor.groupby("skenario", sort=False)[METRIK].mean().round(2)
            simpan_csv(rata, OUT / f"rerata_{nama_acuan}.csv")
            lebar = skor.pivot(index="doc_id", columns="skenario", values=METRIK)
            tab = [{"varian": v, "acuan": nama_acuan, "perbandingan": f"S2_{v} vs {p}", "metrik": m,
                    "rerata_varian": round(lebar[(m, f"S2_{v}")].mean(), 2), "rerata_pembanding": round(lebar[(m, p)].mean(), 2),
                    **u_tabel(lebar[(m, f"S2_{v}")], lebar[(m, p)])}
                   for p in ("S2 (lama)", "S1 (lama)", "S0 (lama)") for m in METRIK]
            simpan_csv(pd.DataFrame(tab), OUT / f"perbandingan_{nama_acuan}.csv", index=False)
            semua += tab
            print(f"\n=== {v} | {nama_acuan} ===\n{rata}")
    if not semua:
        sys.exit("Belum ada varian yang selesai dilatih.")
    simpan_csv(pd.DataFrame(semua), OUT_ROOT / "perbandingan_semua.csv", index=False)
    print(f"\nTersimpan: {OUT_ROOT / 'perbandingan_semua.csv'}")


def evaluasi_ulang(prediksi_lama: Path):
    """Tanpa pelatihan: prediksi lama dinilai ulang dengan ROUGE setelah stopword/stemming."""
    from src.metrik import skor_rouge
    pred = baca_csv_aman(prediksi_lama)
    perlakuan = {"asli": (False, False), "tanpa_stopword": (True, False),
                 "stemming": (False, True), "tanpa_stopword+stemming": (True, True)}
    baris, per_dok = [], []
    for nama, (sw, st) in perlakuan.items():
        acuan = [ubah(t, sw, st) for t in pred["abstrak_final"]]
        skor = {}
        for s in ("S0", "S1", "S2"):
            r = skor_rouge([ubah(t, sw, st) for t in pred[s]], acuan)
            skor[s] = r
            baris.append({"perlakuan": nama, "skenario": s, **r.mean().round(2).to_dict()})
            per_dok.append(r.assign(perlakuan=nama, skenario=s, doc_id=pred["doc_id"].values))
        for p in ("S1", "S0"):
            for m in ("ROUGE-1", "ROUGE-2", "ROUGE-L"):
                u = u_tabel(skor["S2"][m], skor[p][m])
                baris.append({"perlakuan": nama, "skenario": f"S2 vs {p}", "metrik": m,
                              "U>": u["U>"], "selisih_rerata": u["selisih_rerata"]})
    OUT = aman(OUT_ROOT / "evaluasi_ulang")
    tab = pd.DataFrame(baris)
    simpan_csv(tab, OUT / "rouge_perlakuan.csv", index=False)
    simpan_csv(pd.concat(per_dok, ignore_index=True), OUT / "rouge_per_dokumen.csv", index=False)
    stop, _ = _sastrawi()
    simpan_json({"jumlah_stopword_sastrawi": len(stop), "contoh_stopword": sorted(stop)[:40]}, OUT / "info_stopword.json")
    with pd.option_context("display.width", 160, "display.max_rows", 200):
        print(tab)
    print(f"\nTersimpan di {OUT}")


def cek():
    """Dengan transformasi nol dan batas 512, pembentuk teks sumber varian harus menghasilkan
    teks sumber yang IDENTIK dengan dataset utama. Jika tidak, varian tidak dapat dibandingkan."""
    from src.tokenizer_indobart import IndoBARTTokenizer
    tok = IndoBARTTokenizer.from_pretrained()
    cfg = {"stopword": False, "stem": False, "maks": 512, "kuota4": C.KUOTA_BAB4, "kuota3": C.KUOTA_BAB3}
    beda = [d["doc_id"] for d in baca_dataset_utama() if bentuk_sumber(d, cfg, tok)["teks_sumber"] != d["teks_sumber"]]
    print(f"Teks sumber berbeda: {len(beda)} dari 300 dokumen", beda[:5])
    print("OK, pembentuk teks sumber varian setara dengan versi utama." if not beda else "PERIKSA perbedaan di atas.")
    print("Contoh transformasi (butuh Sastrawi):")
    contoh = "Penelitian ini bertujuan untuk mengembangkan sistem peringkasan menggunakan metode Fuzzy C-Means."
    for sw, st in ((True, False), (False, True), (True, True)):
        print(f"  stopword={sw}, stem={st}: {ubah(contoh, sw, st)}")


def rekap():
    out = []
    for v in VARIAN:
        f = OUT_ROOT / v / "rerata_skor.csv"
        if not f.exists(): continue
        r = pd.read_csv(f)
        rp = json.loads((OUT_ROOT / v / "ringkasan_pelatihan.json").read_text(encoding="utf-8"))
        for _, x in r.iterrows():
            out.append({"varian": v, "skenario": x["skenario"], **{m: x[m] for m in METRIK},
                        "epoch_terbaik": rp["epoch_terbaik"], "menit": rp["total_menit"]})
    if not out:
        sys.exit("Belum ada varian yang selesai dilatih.")
    tab = pd.DataFrame(out)
    simpan_csv(tab, OUT_ROOT / "rekap_tambahan.csv", index=False)
    with pd.option_context("display.width", 160):
        print(tab)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("perintah", choices=["cek", "evaluasi-ulang", "latih", "rekap", "bandingkan"])
    ap.add_argument("--prediksi-lama", type=Path, default=C.OUT_DIR / "prediksi_uji.csv",
                    help="CSV prediksi S0/S1/S2 lama (hanya dibaca); bawaan hasil/prediksi_uji.csv")
    ap.add_argument("--varian", choices=list(VARIAN))
    ap.add_argument("--lanjut", action="store_true")
    ap.add_argument("--ulang", action="store_true")
    ap.add_argument("--batch-generasi", type=int, default=C.BATCH_GENERASI,
                    help="jumlah dokumen per beam search (bawaan 2); pakai 1 bila memori GPU habis")
    a = ap.parse_args()
    if a.perintah == "cek": cek()
    elif a.perintah == "evaluasi-ulang": evaluasi_ulang(a.prediksi_lama)
    elif a.perintah == "bandingkan": bandingkan(a.prediksi_lama)
    elif a.perintah == "rekap": rekap()
    else:
        if not a.varian: sys.exit("Sebutkan --varian " + "|".join(VARIAN))
        global BATCH_GEN
        BATCH_GEN = a.batch_generasi
        try:
            latih(a.varian, a.lanjut, a.ulang)
        except RuntimeError as e:   # torch.cuda.OutOfMemoryError adalah turunan RuntimeError
            if "out of memory" not in str(e).lower():
                raise
            log = OUT_ROOT / a.varian / "log_pelatihan.csv"
            ep = len(pd.read_csv(log)) if log.exists() else 0
            print("\n" + "=" * 70)
            print(f"MEMORI GPU HABIS. Epoch yang sudah selesai dan tersimpan: {ep}.")
            print("Hasil lama tidak tersentuh. Lanjutkan dengan:")
            print(f"  python eksperimen_tambahan.py latih --varian {a.varian} --lanjut --batch-generasi 1")
            print("=" * 70)
            sys.exit(1)


if __name__ == "__main__":
    main()
