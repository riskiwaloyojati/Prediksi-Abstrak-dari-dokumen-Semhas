"""
LANGKAH 04 — Fine-tuning IndoBART-v2 dan pemilihan checkpoint (Subbab 3.5, Tabel 3.3, Gambar 3.6).

Alur (sama dengan proposal):
  1. muat indobenchmark/indobart-v2 + tokenizer, seed 42
  2. tokenisasi sumber (<=512) dan abstrak (<= P95 data latih); padding label = -100
  3. batch per langkah diacak tiap epoch
  4. forward -> loss NLL -> backward; akumulasi gradien sampai batch efektif 8 -> Adam step -> zero_grad
  5. akhir epoch: StepLR (gamma 0,9), hitung loss validasi, bangkitkan abstrak validasi -> ROUGE-L
  6. ROUGE-L validasi naik -> simpan checkpoint, patience = 0; jika tidak -> patience + 1
  7. berhenti saat patience = 5 atau epoch = 50; checkpoint terbaik = model S2
Data uji TIDAK disentuh di langkah ini.

Keluaran
  checkpoint/terbaik/                   : model S2
  checkpoint/terakhir.pt                : status untuk melanjutkan (--lanjut) bila sesi Colab terputus
  hasil/log_pelatihan.csv               : epoch, lr, loss latih, loss validasi, ROUGE-L validasi, waktu
  hasil/gambar_kurva_loss.png, hasil/gambar_rougeL_validasi.png
  hasil/lingkungan.json                 : GPU & versi pustaka
  hasil/ringkasan_pelatihan.json

  hasil/config_dipakai.py, hasil/checkpoint_hash.json : jejak reproduktibilitas

Jalankan:  python langkah_04_finetune.py                 (seed utama 42, atau --lanjut)
           python langkah_04_finetune.py --seed 43       (uji pengulangan; hasil di hasil/seed_43/,
                                                          checkpoint di checkpoint/seed_43/)
Seed hanya memengaruhi pelatihan (urutan acak data latih, dropout). Pembagian data tetap SEED_SPLIT.
"""
from __future__ import annotations

import argparse
import math
import shutil
import time

import pandas as pd
import torch

import config as C
from src.metrik import rouge_l_rerata
from src.model import bangkitkan, baca_dataset, loader, muat_model, ukuran_kelompok
from src.tokenizer_indobart import IndoBARTTokenizer, periksa_konsistensi
from src.utils import baca_json, hash_berkas, info_lingkungan, set_seed, simpan_json


@torch.no_grad()
def loss_validasi(model, dl, device) -> float:
    model.eval()
    total, n_tok = 0.0, 0
    for b in dl:
        b = {k: v.to(device) for k, v in b.items()}
        out = model(**b)
        n = (b["labels"] != -100).sum().item()
        total += out.loss.item() * n
        n_tok += n
    return total / n_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanjut", action="store_true", help="lanjutkan dari checkpoint terakhir seed ini")
    ap.add_argument("--seed", type=int, default=C.SEED_LATIH, help="seed pelatihan (bawaan 42)")
    args = ap.parse_args()
    seed = args.seed
    CKPT, OUT = C.dir_seed(seed)

    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True); CKPT.mkdir(parents=True, exist_ok=True)
    simpan_json({**info_lingkungan(), "seed_latih": seed, "seed_split": C.SEED_SPLIT}, OUT / "lingkungan.json")
    shutil.copy(C.ROOT / "config.py", OUT / "config_dipakai.py")

    stat = baca_json(C.PROCESSED_DIR / "statistik_panjang.json")
    tok = IndoBARTTokenizer.from_pretrained()
    model = muat_model(C.MODEL_NAME, device)
    simpan_json(periksa_konsistensi(tok, model.config), OUT / "tokenizer_cek.json")
    if C.GRADIENT_CHECKPOINTING:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    latih, val = baca_dataset("latih"), baca_dataset("validasi")
    dl_latih = loader(latih, tok, stat["panjang_target_maks_token"], C.BATCH_PER_STEP, acak=True, seed=seed)
    dl_val = loader(val, tok, stat["panjang_target_maks_token"], C.BATCH_PER_STEP, acak=False)
    sumber_val, acuan_val = [r["teks_sumber"] for r in val], [r["abstrak"] for r in val]

    opt = torch.optim.Adam(model.parameters(), lr=C.LEARNING_RATE, betas=C.ADAM_BETAS, eps=C.ADAM_EPS)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=C.STEP_GAMMA)

    mulai_epoch, terbaik, patience, log = 1, -math.inf, 0, []
    path_status = CKPT / "terakhir.pt"
    if args.lanjut and path_status.exists():
        s = torch.load(path_status, map_location=device, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        mulai_epoch, terbaik, patience, log = s["epoch"] + 1, s["terbaik"], s["patience"], s["log"]
        torch.set_rng_state(s["rng"])
        print(f"Melanjutkan dari epoch {s['epoch']} (ROUGE-L terbaik {terbaik:.2f}, patience {patience})")

    for epoch in range(mulai_epoch, C.MAX_EPOCH + 1):
        t0 = time.time()
        lr_epoch = opt.param_groups[0]["lr"]
        model.train()
        opt.zero_grad()
        jumlah_loss, jumlah_batch = 0.0, 0
        n_langkah = len(dl_latih)
        for i, b in enumerate(dl_latih, start=1):
            b = {k: v.to(device) for k, v in b.items()}
            loss = model(**b).loss                      # NLL token target (label -100 diabaikan)
            (loss / ukuran_kelompok(i, n_langkah, C.GRAD_ACCUM)).backward()
            jumlah_loss += loss.item(); jumlah_batch += 1
            if i % C.GRAD_ACCUM == 0 or i == n_langkah:  # batch efektif 8
                opt.step()
                opt.zero_grad()
        sched.step()                                     # step decay per epoch

        vloss = loss_validasi(model, dl_val, device)
        pred_val = bangkitkan(model, tok, sumber_val, stat, device)
        rl = rouge_l_rerata(pred_val, acuan_val)

        membaik = rl > terbaik
        if membaik:
            terbaik, patience = rl, 0
            model.save_pretrained(CKPT / "terbaik")
        else:
            patience += 1
        baris = {"epoch": epoch, "learning_rate": lr_epoch, "loss_latih": jumlah_loss / jumlah_batch,
                 "loss_validasi": vloss, "rougeL_validasi": rl, "checkpoint_disimpan": membaik,
                 "patience": patience, "detik": round(time.time() - t0, 1)}
        log.append(baris)
        pd.DataFrame(log).to_csv(OUT / "log_pelatihan.csv", index=False)
        print(" | ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in baris.items()))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "terbaik": terbaik, "patience": patience, "log": log,
                    "rng": torch.get_rng_state()}, path_status)
        if patience >= C.PATIENCE:
            print(f"Early stopping pada epoch {epoch}")
            break

    lg = pd.DataFrame(log)
    best = lg.loc[lg["rougeL_validasi"].idxmax()]
    simpan_json({"epoch_dijalankan": int(lg["epoch"].max()), "epoch_terbaik": int(best["epoch"]),
                 "rougeL_validasi_terbaik": float(best["rougeL_validasi"]),
                 "berhenti_karena": "early stopping" if patience >= C.PATIENCE else "epoch maksimum",
                 "total_menit": round(lg["detik"].sum() / 60, 1),
                 "jumlah_latih": len(latih), "jumlah_validasi": len(val),
                 "langkah_update_per_epoch": math.ceil(len(dl_latih) / C.GRAD_ACCUM),
                 "seed_latih": seed, "seed_split": C.SEED_SPLIT},
                OUT / "ringkasan_pelatihan.json")
    berkas = [p for p in (CKPT / "terbaik").glob("*") if p.suffix in (".safetensors", ".bin")]
    simpan_json({p.name: hash_berkas(p) for p in berkas}, OUT / "checkpoint_hash.json")
    gambar_kurva(lg, int(best["epoch"]), OUT)


def gambar_kurva(lg: pd.DataFrame, epoch_terbaik: int, OUT=C.OUT_DIR):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(lg["epoch"], lg["loss_latih"], marker="o", ms=3, label="Loss latih")
    ax.plot(lg["epoch"], lg["loss_validasi"], marker="s", ms=3, label="Loss validasi")
    ax.axvline(epoch_terbaik, color="grey", ls="--", label=f"Checkpoint terpilih (epoch {epoch_terbaik})")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss (NLL)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "gambar_kurva_loss.png", dpi=300)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(lg["epoch"], lg["rougeL_validasi"], marker="o", ms=3, color="#C44E52")
    ax.axvline(epoch_terbaik, color="grey", ls="--")
    ax.set_xlabel("Epoch"); ax.set_ylabel("ROUGE-L F1 validasi (0–100)"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "gambar_rougeL_validasi.png", dpi=300)


if __name__ == "__main__":
    main()
