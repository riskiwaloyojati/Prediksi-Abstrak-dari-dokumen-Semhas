"""
DIAGNOSA BUG — kata pertama hilang pada keluaran S1/S2 (±10 menit di GTX 1660 Ti).

Tidak mengubah berkas apa pun; hanya mencetak hasil dan menyimpan hasil/diagnosa_bug.json.

Gejala: keluaran S1 dan S2 dimulai dari KATA KEDUA teks sumber
        ("bahasa arab merupakan ..." -> "arab merupakan ..."), kadang kata pertama diganti
        kata lain ("pandemi covid-19 yang terjadi" -> "perubahan iklim global yang terjadi").
Dugaan : IndoBART dipralatih (fairseq) dengan masukan encoder "<s> X </s> [lang]", sehingga
         posisi pertama encoder dianggap token <s> dan isinya diabaikan. Pipeline sekarang
         memberi "X </s> [indonesian]" tanpa <s>, sehingga kata pertama X 'tertelan'.

Uji (S1 = model asli, pada N dokumen uji; ukuran: % keluaran yang kata pertamanya = kata pertama
sumber; S1 cenderung menyalin sumber sehingga ukuran ini tepat):
  A  encoder  X </s> [ind]        decoder mulai [ind]           (pipeline sekarang)
  B  encoder  <s> X </s> [ind]    decoder mulai [ind]
  C  encoder  <s> X </s> [ind]    decoder mulai [ind] <s>
  D  encoder  X </s> [ind]        decoder mulai [ind] <s>
  E  encoder  <s> X </s>          decoder mulai </s> <s>        (konvensi BART Hugging Face)
Juga dicetak ID token mentah 8 langkah pertama untuk dokumen pertama (A) supaya terlihat apakah
kata pertama memang tidak pernah dibangkitkan atau hanya terbuang saat decode.

Jalankan: python diagnosa_bug.py            (bawaan N=12 dokumen uji)
          python diagnosa_bug.py --n 30
"""
from __future__ import annotations

import argparse
import json

import torch

import config as C
from src.model import baca_dataset, muat_model
from src.tokenizer_indobart import IndoBARTTokenizer


def kata_pertama(s: str) -> str:
    w = s.lower().split()
    return w[0] if w else ""


@torch.no_grad()
def bangkit(model, tok, teks, enc_awal, enc_akhir, dec_awal, device, maks=60):
    hasil, mentah = [], []
    for t in teks:
        ids = enc_awal + tok.encode(t)[: C.MAX_SOURCE_LEN - len(enc_awal) - len(enc_akhir)] + enc_akhir
        x = torch.tensor([ids], device=device)
        out = model.generate(
            input_ids=x, attention_mask=torch.ones_like(x),
            decoder_input_ids=torch.tensor([dec_awal], device=device),
            # wajib diisi: tanpa ini transformers menambahkan decoder_start_token_id bawaan config (2 = </s>)
            # di depan decoder_input_ids sehingga urutan awal decoder salah
            decoder_start_token_id=dec_awal[0],
            eos_token_id=tok.eos_id, pad_token_id=tok.pad_id, bos_token_id=tok.bos_id,
            forced_bos_token_id=None, forced_eos_token_id=None,
            num_beams=C.NUM_BEAMS, no_repeat_ngram_size=C.NO_REPEAT_NGRAM_SIZE,
            max_new_tokens=maks, early_stopping=True)
        o = out[0].tolist()
        mentah.append(o)
        hasil.append(tok.decode(o))          # token khusus (<s>, </s>, [indonesian], dst.) disaring decode
    return hasil, mentah


def potongan(tok, i):
    nama = {tok.bos_id: "<s>", tok.eos_id: "</s>", tok.pad_id: "<pad>", tok.unk_id: "<unk>",
            40000: "[javanese]", 40001: "[sundanese]", 40002: "[indonesian]", 40003: "<mask>"}
    if i in nama:
        return nama[i]
    try:
        return tok.sp.id_to_piece(i)
    except Exception:
        return f"<id {i}>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = IndoBARTTokenizer.from_pretrained()
    uji = baca_dataset("uji")[: args.n]
    teks = [r["teks_sumber"] for r in uji]
    target = [kata_pertama(t) for t in teks]
    s, e, L = tok.bos_id, tok.eos_id, tok.lang_id

    import pandas as pd
    pred = pd.read_csv(C.OUT_DIR / "prediksi_uji.csv", encoding="utf-8").set_index("doc_id")
    s1_pipeline = [str(pred.loc[r["doc_id"], "S1"]) for r in uji]

    varian = {
        "A_sekarang": ([], [e, L], [L]),
        "B_enc<s>": ([s], [e, L], [L]),
        "C_enc<s>_dec<s>": ([s], [e, L], [L, s]),
        "D_dec<s>": ([], [e, L], [L, s]),
        "E_konvensi_HF": ([s], [e], [e, s]),
    }
    laporan = {}
    for nama_model, path in (("S1", C.MODEL_NAME), ("S2_seed42", str(C.CKPT_DIR / "terbaik"))):
        try:
            model = muat_model(path, device)
        except Exception as ex:  # checkpoint S2 belum ada
            print(f"[lewati {nama_model}] {ex}")
            continue
        model.eval()
        laporan[nama_model] = {}
        for nama, (ea, ez, da) in varian.items():
            if nama_model == "S2_seed42" and nama not in ("A_sekarang", "B_enc<s>", "C_enc<s>_dec<s>"):
                continue
            keluar, mentah = bangkit(model, tok, teks, ea, ez, da, device)
            cocok = sum(kata_pertama(k) == t for k, t in zip(keluar, target))
            laporan[nama_model][nama] = {"kata_pertama_benar": f"{cocok}/{len(teks)}",
                                         "contoh": [(t[:60], k[:60]) for t, k in zip(teks[:3], keluar[:3])]}
            print(f"\n=== {nama_model} | {nama}: kata pertama benar {cocok}/{len(teks)}")
            for t, k in zip(teks[:3], keluar[:3]):
                print(f"  sumber : {t[:70]}\n  keluar : {k[:70]}")
            if nama_model == "S1" and nama == "A_sekarang":
                sama = sum(k.split()[:5] == p.lower().split()[:5] for k, p in zip(keluar, s1_pipeline))
                print(f"  [cek] 5 kata awal A sama dengan S1 di prediksi_uji.csv: {sama}/{len(teks)}")
                laporan.setdefault("cek_A_vs_pipeline", f"{sama}/{len(teks)}")
                ids0 = tok.encode(teks[0])[:4]
                print("  token sumber dok-1 :", [potongan(tok, i) for i in ids0])
                print("  token keluaran     :", [potongan(tok, i) for i in mentah[0][:8]])
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    C.OUT_DIR.mkdir(exist_ok=True)
    json.dump(laporan, open(C.OUT_DIR / "diagnosa_bug.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nTersimpan: hasil/diagnosa_bug.json — kirim berkas ini atau salin keluaran di atas.")


if __name__ == "__main__":
    main()
