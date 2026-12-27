"""
Metrik evaluasi (Subbab 3.7) dan statistik karakteristik dataset (Subbab 3.2.4).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
from src.teks import kata


# ------------------------------------------------------------------- ROUGE
def skor_rouge(prediksi: list[str], acuan: list[str]) -> pd.DataFrame:
    """F1 ROUGE-1/2/L (skala 0–100), tanpa stemming, huruf kecil."""
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    baris = []
    for p, a in zip(prediksi, acuan):
        s = sc.score(a.lower(), p.lower())  # score(target, prediction)
        baris.append({"ROUGE-1": s["rouge1"].fmeasure * 100,
                      "ROUGE-2": s["rouge2"].fmeasure * 100,
                      "ROUGE-L": s["rougeL"].fmeasure * 100})
    return pd.DataFrame(baris)


def rouge_l_rerata(prediksi: list[str], acuan: list[str]) -> float:
    return float(skor_rouge(prediksi, acuan)["ROUGE-L"].mean())


# --------------------------------------------------------------- BERTScore
def skor_bertscore(prediksi: list[str], acuan: list[str], device=None) -> tuple[pd.Series, dict]:
    """F1 BERTScore (skala 0–100), bert-base-multilingual-cased, tanpa baseline rescaling,
    lapisan bawaan pustaka. Teks diubah ke huruf kecil seperti pada ROUGE agar
    keluaran model (huruf kecil, mengikuti IndoNLG) dan S0 diperlakukan sama."""
    import bert_score
    from bert_score.utils import model2layers
    from transformers import AutoTokenizer
    p = [x.lower() for x in prediksi]
    a = [x.lower() for x in acuan]
    _, _, f1 = bert_score.score(p, a, model_type=C.BERTSCORE_MODEL,
                                rescale_with_baseline=C.BERTSCORE_RESCALE,
                                device=device, verbose=False, batch_size=16)
    tk = AutoTokenizer.from_pretrained(C.BERTSCORE_MODEL)
    panjang_acuan = [len(tk.encode(x)) for x in a]
    panjang_pred = [len(tk.encode(x)) for x in p]
    info = {
        "model": C.BERTSCORE_MODEL,
        "num_layers": model2layers.get(C.BERTSCORE_MODEL),
        "rescale_with_baseline": C.BERTSCORE_RESCALE,
        "bert_score_version": bert_score.__version__,
        "acuan_melebihi_512_wordpiece": int(sum(n > 512 for n in panjang_acuan)),
        "prediksi_melebihi_512_wordpiece": int(sum(n > 512 for n in panjang_pred)),
    }
    return pd.Series(f1.numpy() * 100, name="BERTScore"), info


# ---------------------------------------------------- ringkasan & Pers. 3.1–3.3
def ringkas(df: pd.DataFrame) -> pd.DataFrame:
    """Rerata, median, simpangan baku, min, Q1, Q3, maks per kolom."""
    return pd.DataFrame({
        "rerata": df.mean(), "median": df.median(), "simpangan_baku": df.std(ddof=1),
        "min": df.min(), "Q1": df.quantile(0.25), "Q3": df.quantile(0.75), "maks": df.max(),
    })


def persentase_unggul(s2: pd.Series, sk: pd.Series, desimal: int = C.DESIMAL_SERI) -> dict:
    """Persamaan 3.1–3.3: U>, U<, U= (persen)."""
    a, b = s2.round(desimal).to_numpy(), sk.round(desimal).to_numpy()
    n = len(a)
    u_lebih = (a > b).sum() / n * 100
    u_kurang = (a < b).sum() / n * 100
    u_sama = (a == b).sum() / n * 100          # dihitung langsung -> tidak muncul -0,00
    return {"N": n, "U>": u_lebih, "U<": u_kurang, "U=": u_sama,
            "selisih_rerata": float(np.mean(a - b)), "selisih_median": float(np.median(a) - np.median(b))}


# ------------------------------------------------- karakteristik dataset (3.2.4)
def ngram(tokens: list[str], n: int) -> list[tuple]:
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def proporsi_ngram_baru(ringkasan: str, sumber: str, n: int) -> float:
    """Persentase n-gram ringkasan yang tidak muncul di sumber (Grusky et al., 2018)."""
    r = ngram(kata(ringkasan), n)
    if not r:
        return float("nan")
    s = set(ngram(kata(sumber), n))
    return sum(g not in s for g in r) / len(r) * 100


def proporsi_kata_muncul(abstrak: str, bab: str) -> float:
    """Persentase kata (token) abstrak yang muncul di suatu bab."""
    a = kata(abstrak)
    if not a:
        return float("nan")
    v = set(kata(bab))
    return sum(w in v for w in a) / len(a) * 100
