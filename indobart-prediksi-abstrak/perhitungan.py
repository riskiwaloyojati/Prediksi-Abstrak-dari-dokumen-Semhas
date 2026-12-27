"""
Menelusuri asal setiap angka pada Persamaan 2.1-2.7 untuk SATU dokumen uji.

Cara pakai (dari folder eksperimen_indobart_semhas, lingkungan yang sama dengan eksperimen):
    python jelaskan_rumus_satu_dokumen.py --doc <doc_id> --skenario S2

Masukan : hasil/prediksi_uji.csv   (abstrak_final dan keluaran S0/S1/S2)
Pembanding: hasil/skor_per_dokumen.csv (skor yang dilaporkan di BAB IV)
"""
import argparse
import collections
import re

import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--doc", required=True, help="doc_id pada hasil/prediksi_uji.csv")
p.add_argument("--skenario", default="S2", choices=["S0", "S1", "S2"])
p.add_argument("--hasil", default="hasil")
a = p.parse_args()

pred = pd.read_csv(f"{a.hasil}/prediksi_uji.csv")
skor = pd.read_csv(f"{a.hasil}/skor_per_dokumen.csv")
row = pred[pred.doc_id == a.doc].iloc[0]
ref_text, hyp_text = str(row.abstrak_final), str(row[a.skenario])
file_row = skor[(skor.doc_id == a.doc) & (skor.skenario == a.skenario)].iloc[0]

garis = "=" * 70
print(garis)
print(f"Dokumen : {a.doc}   Skenario: {a.skenario}")
print(garis)

# ---------------------------------------------------------------- ROUGE
# Tokenisasi sama dengan rouge-score: huruf kecil, selain huruf/angka jadi spasi, tanpa stemming
def tok(t):
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).split()

def ngram(t, n):
    return collections.Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))

def lcs(x, y):
    prev = [0] * (len(y) + 1)
    for u in x:
        cur = [0]
        for j, v in enumerate(y):
            cur.append(prev[j] + 1 if u == v else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]

ref, hyp = tok(ref_text), tok(hyp_text)
print(f"\nJumlah kata abstrak final |x| = {len(ref)}")
print(f"Jumlah kata keluaran      |y| = {len(hyp)}")

for n, nama in ((1, "ROUGE-1"), (2, "ROUGE-2")):
    cx, cy = ngram(ref, n), ngram(hyp, n)
    cocok = cx & cy
    m = sum(cocok.values())
    P, R = m / sum(cy.values()), m / sum(cx.values())
    F = 2 * P * R / (P + R) if P + R else 0
    print(f"\n--- {nama} ---")
    print(f"Count_match = {m}   Count_y = {sum(cy.values())}   Count_x = {sum(cx.values())}")
    print(f"Contoh n-gram yang cocok: {[' '.join(k) for k in list(cocok)[:12]]}")
    print(f"P (Pers. 2.1) = {m}/{sum(cy.values())} = {P:.4f}")
    print(f"R (Pers. 2.2) = {m}/{sum(cx.values())} = {R:.4f}")
    print(f"F1 (Pers. 2.5) x 100 = {F * 100:.2f}   | di berkas: {file_row[nama]:.2f}")

L = lcs(ref, hyp)
P, R = L / len(hyp), L / len(ref)
F = 2 * P * R / (P + R) if P + R else 0
print("\n--- ROUGE-L ---")
print(f"LCS(x, y) = {L} kata")
print(f"P (Pers. 2.3) = {L}/{len(hyp)} = {P:.4f}")
print(f"R (Pers. 2.4) = {L}/{len(ref)} = {R:.4f}")
print(f"F1 (Pers. 2.5) x 100 = {F * 100:.2f}   | di berkas: {file_row['ROUGE-L']:.2f}")

# ------------------------------------------------------------ BERTScore
# Sama dengan pustaka bert-score: model bert-base-multilingual-cased, lapisan ke-9,
# tanpa idf dan tanpa baseline rescaling; token [CLS] dan [SEP] tidak dihitung.
MODEL, LAYER = "bert-base-multilingual-cased", 9
tk = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL, output_hidden_states=True).eval()

def emb(text):
    enc = tk(text, return_tensors="pt", truncation=True, max_length=510)
    with torch.no_grad():
        h = model(**enc).hidden_states[LAYER][0]
    h = h[1:-1]                                  # buang [CLS] dan [SEP]
    h = h / h.norm(dim=-1, keepdim=True)         # normalisasi -> dot product = cosine similarity
    toks = tk.convert_ids_to_tokens(enc["input_ids"][0][1:-1])
    return h, toks

X, tx = emb(ref_text)
Y, ty = emb(hyp_text)
S = X @ Y.T                                      # matriks cosine similarity |x| x |y|

R_b = S.max(dim=1).values.mean().item()          # Pers. 2.6
P_b = S.max(dim=0).values.mean().item()          # Pers. 2.7
F_b = 2 * P_b * R_b / (P_b + R_b)                # Pers. 2.5

print("\n--- BERTScore ---")
print(f"Jumlah token BERT: |x| = {len(tx)}, |y| = {len(ty)}")
print("Contoh pasangan token (token abstrak final -> token keluaran paling mirip, cosine):")
best = S.max(dim=1)
for i in range(min(10, len(tx))):
    print(f"  {tx[i]:>15s} -> {ty[best.indices[i]]:<15s} {best.values[i]:.4f}")
print(f"R_BERT (Pers. 2.6) = rerata {len(tx)} nilai maksimum per baris = {R_b:.4f}")
print(f"P_BERT (Pers. 2.7) = rerata {len(ty)} nilai maksimum per kolom = {P_b:.4f}")
print(f"F1 (Pers. 2.5) x 100 = {F_b * 100:.2f}   | di berkas: {file_row['BERTScore']:.2f}")

try:
    from bert_score import score
    Pp, Rp, Fp = score([hyp_text], [ref_text], model_type=MODEL, lang="id", verbose=False)
    print(f"Pembanding pustaka bert-score: P={Pp.item():.4f} R={Rp.item():.4f} F1x100={Fp.item() * 100:.2f}")
except Exception as e:
    print(f"(pustaka bert-score tidak dipanggil: {e})")
print(garis)
