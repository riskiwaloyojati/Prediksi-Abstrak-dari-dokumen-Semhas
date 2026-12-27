"""
Data loader, pembangkitan (beam search), dan pemuatan model IndoBART-v2.
"""
from __future__ import annotations

import json

import torch
from torch.utils.data import DataLoader, Dataset

import config as C


def baca_dataset(split: str | None = None) -> list[dict]:
    rec = [json.loads(x) for x in open(C.PROCESSED_DIR / "dataset.jsonl", encoding="utf-8")]
    return [r for r in rec if split is None or r["split"] == split]


class DataRingkasan(Dataset):
    def __init__(self, rec: list[dict], tok, maks_target: int):
        self.rec, self.tok, self.maks_target = rec, tok, maks_target

    def __len__(self):
        return len(self.rec)

    def __getitem__(self, i):
        r = self.rec[i]
        enc = self.tok.ids_encoder(self.tok.encode(r["teks_sumber"]))
        dec, lab = self.tok.ids_decoder_dan_label(self.tok.encode(r["abstrak"]), self.maks_target)
        return enc, dec, lab


def buat_collate(pad_id: int):
    def collate(batch):
        enc, dec, lab = zip(*batch)
        le, ld = max(map(len, enc)), max(map(len, dec))
        x = torch.full((len(batch), le), pad_id); xm = torch.zeros_like(x)
        y = torch.full((len(batch), ld), pad_id); ym = torch.zeros_like(y)
        z = torch.full((len(batch), ld), -100)          # padding label diabaikan pada loss
        for i, (e, d, l) in enumerate(batch):
            x[i, :len(e)] = torch.tensor(e); xm[i, :len(e)] = 1
            y[i, :len(d)] = torch.tensor(d); ym[i, :len(d)] = 1
            z[i, :len(l)] = torch.tensor(l)
        return {"input_ids": x, "attention_mask": xm, "decoder_input_ids": y,
                "decoder_attention_mask": ym, "labels": z}
    return collate


def loader(rec, tok, maks_target, batch, acak, seed=C.SEED_LATIH):
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(DataRingkasan(rec, tok, maks_target), batch_size=batch, shuffle=acak,
                      collate_fn=buat_collate(tok.pad_id), generator=g if acak else None)


def ukuran_kelompok(i: int, n_langkah: int, akumulasi: int) -> int:
    """Jumlah batch pada kelompok akumulasi tempat batch ke-i (mulai 1) berada.
    Kelompok terakhir bisa lebih kecil (mis. 180 data, akumulasi 8 -> kelompok terakhir 4),
    sehingga loss dibagi ukuran kelompok sebenarnya, bukan selalu 8."""
    awal = (i - 1) // akumulasi * akumulasi
    return min(akumulasi, n_langkah - awal)


def muat_model(path_atau_nama: str = C.MODEL_NAME, device="cuda"):
    from transformers import AutoModelForSeq2SeqLM
    model = AutoModelForSeq2SeqLM.from_pretrained(path_atau_nama).float()  # presisi fp32
    return model.to(device)


@torch.no_grad()
def bangkitkan(model, tok, teks_sumber: list[str], stat: dict, device="cuda",
               batch: int = C.BATCH_GENERASI) -> list[str]:
    """Beam search 5, length_penalty 1.0, no_repeat_ngram_size 3,
    panjang keluaran = P5..P95 panjang abstrak data latih (token).
    Decoder diawali [indonesian] <s> (lihat tokenizer_indobart.py). max_length/min_length pada
    generate() ikut menghitung 2 token awal tersebut (dan </s> untuk max), maka +2/+3."""
    model.eval()
    hasil = []
    for i in range(0, len(teks_sumber), batch):
        ids = [tok.ids_encoder(tok.encode(t)) for t in teks_sumber[i:i + batch]]
        le = max(map(len, ids))
        x = torch.full((len(ids), le), tok.pad_id); m = torch.zeros_like(x)
        for j, e in enumerate(ids):
            x[j, :len(e)] = torch.tensor(e); m[j, :len(e)] = 1
        awal = torch.tensor([tok.awal_decoder] * len(ids), device=device)
        out = model.generate(
            input_ids=x.to(device), attention_mask=m.to(device),
            decoder_input_ids=awal,
            # wajib sama dengan token pertama awal_decoder; bila kosong transformers menambahkan
            # decoder_start_token_id bawaan config (2 = </s>) di depan decoder_input_ids
            decoder_start_token_id=tok.lang_id, eos_token_id=tok.eos_id,
            pad_token_id=tok.pad_id, bos_token_id=tok.bos_id, forced_bos_token_id=None,
            forced_eos_token_id=None,
            num_beams=C.NUM_BEAMS, length_penalty=C.LENGTH_PENALTY,
            no_repeat_ngram_size=C.NO_REPEAT_NGRAM_SIZE, early_stopping=True,
            min_length=stat["keluaran_min_token"] + len(tok.awal_decoder),
            max_length=stat["keluaran_maks_token"] + len(tok.awal_decoder) + 1,
        )
        hasil += [tok.decode(o) for o in out.tolist()]
    return hasil
