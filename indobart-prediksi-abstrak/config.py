"""
Konfigurasi eksperimen — seluruh nilai mengikuti proposal (Bab III).

Jangan mengubah nilai di bawah setelah data dianalisis: proposal menetapkan
satu konfigurasi tetap (Subbab 3.5) dan kuota token sebagai keputusan desain
yang tidak disetel memakai data validasi/uji (Subbab 3.3.3).
"""
import os
import sys
from pathlib import Path

# Windows: konsol/Jupyter memakai cp1252 -> karakter seperti "≥", "–", "±" membuat print() error.
for _aliran in (sys.stdout, sys.stderr):
    try:
        _aliran.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# peringatan cache Hugging Face di Windows (symlink) tidak memengaruhi hasil
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# ---------------------------------------------------------------- lokasi data
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                 # masukan mentah dari peneliti
PDF_DIR = RAW_DIR / "semhas_pdf"           # PDF dokumen seminar hasil
FINAL_PDF_DIR = RAW_DIR / "final_pdf"      # PDF skripsi final (sumber abstrak acuan)
META_SEMHAS_CSV = RAW_DIR / "metadata_semhas.csv"
ETHESES_CSV = RAW_DIR / "etheses.csv"      # abstrak final dari etheses
CEK_MANUAL_CSV = RAW_DIR / "cek_manual.csv"  # keputusan pencocokan manual
KOREKSI_TEKS_RUSAK_CSV = RAW_DIR / "koreksi_teks_rusak.csv"  # koreksi manual deteksi teks rusak

INTERIM_DIR = DATA_DIR / "interim"         # hasil ekstraksi per dokumen
PROCESSED_DIR = DATA_DIR / "processed"     # dataset final + split
OUT_DIR = ROOT / "hasil"                   # tabel, gambar, log untuk Bab IV
CKPT_DIR = ROOT / "checkpoint"

# ------------------------------------------------------------ data (3.2)
TAHUN_VALID = list(range(2022, 2027))      # skripsi disahkan 2022–2026
PROPORSI_SPLIT = (0.60, 0.20, 0.20)        # latih : validasi : uji (3.2.5)
SEED_SPLIT = 42                            # pembagian data — TIDAK diubah (3.2.5)
SEED_LATIH = 42                            # seed fine-tuning utama (Tabel 3.3)
SEED = SEED_SPLIT                          # nama lama, dipertahankan
SEED_ULANG = [43, 44, 45, 46]              # seed tambahan; total 5 run (42 + 4 ini) atas permintaan pembimbing
AMBANG_KEMIRIPAN_JUDUL = 0.50              # di bawah ini -> cek manual (3.2.3)
MIN_KARAKTER_PER_HALAMAN = 200             # di bawah ini -> dianggap hasil pindai
MIN_KATA_PER_BAB = 50                      # bab lebih pendek -> "tidak lengkap"
MIN_KATA_ABSTRAK = 50                      # abstrak lebih pendek -> "tidak utuh"

# ------------------------------------- teks rusak akibat encoding font PDF (Tabel 3.2)
# False = hanya dideteksi & dicatat (hasil/log_teks_rusak.csv), dokumen TIDAK dikeluarkan.
# True  = dokumen yang memenuhi aturan di bawah dikeluarkan sebelum pembagian data.
KELUARKAN_TEKS_RUSAK = True   # opsi B (disetujui pembimbing): dokumen teks rusak dikeluarkan sesuai Tabel 3.2
# Aturan: dokumen rusak jika (a) teks sumber memuat >= 1 kalimat rusak, (b) salah satu
# BAB I/III/IV rusak secara keseluruhan, atau (c) abstrak final memuat kalimat rusak.
RUSAK_BAB_MAKS_KATA_UMUM = 6.0             # % kata umum pada satu bab; teks normal ±15–25%
RUSAK_BAB_MIN_KATA_LANGKA = 25.0           # % kata yang hanya muncul di 1 dokumen
RUSAK_DF_KATA_LANGKA = 2                  # kata 'langka' = muncul di <= N dokumen
RUSAK_KAL_MIN_KATA = 8                     # kalimat lebih pendek tidak dinilai
RUSAK_KAL_MAKS_KATA_UMUM = 8.0             # % kata umum pada satu kalimat
RUSAK_KAL_MIN_KATA_LANGKA = 40.0

# --------------------------------------------------------- model (2.5.2)
MODEL_NAME = "indobenchmark/indobart-v2"
SPM_FILENAME = "sentencepiece.bpe.model"
LANG_TOKEN = "[indonesian]"
# IndoNLG melakukan lowercase pada teks sumber & target saat fine-tuning
# (utils/data_utils.py, SummarizationDataset). Diikuti di sini.
LOWERCASE = True

# ------------------------------------------------ teks sumber (3.3.3)
MAX_SOURCE_LEN = 512
KUOTA_BAB4 = 256
KUOTA_BAB3 = 128
# Kuota BAB I = 512 - (token BAB IV terpakai) - (token BAB III terpakai) - k

# ------------------------------------------- pelatihan (Tabel 3.3)
LEARNING_RATE = 1e-5
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
STEP_GAMMA = 0.9                   # step decay tiap 1 epoch
BATCH_PER_STEP = 1                 # GPU 6 GB (GTX 1660 Ti); GPU >= 12 GB boleh 2
GRAD_ACCUM = 8                     # BATCH_PER_STEP * GRAD_ACCUM harus = 8
BATCH_EFEKTIF = 8
MAX_EPOCH = 50
PATIENCE = 5                       # early stopping berdasar ROUGE-L validasi
PERSENTIL_TARGET = 95              # panjang target maksimum (token)
GRADIENT_CHECKPOINTING = False     # aktifkan jika GPU kehabisan memori
# presisi: fp32 (tidak memakai autocast/AMP)

# ------------------------------------------- decoding (Tabel 3.3)
NUM_BEAMS = 5
LENGTH_PENALTY = 1.0
NO_REPEAT_NGRAM_SIZE = 3
PERSENTIL_KELUARAN_MIN = 5
PERSENTIL_KELUARAN_MAX = 95
BATCH_GENERASI = 2                 # beam search 5 cukup boros memori

# ------------------------------------------- evaluasi (3.7)
BERTSCORE_MODEL = "bert-base-multilingual-cased"
BERTSCORE_RESCALE = False
DESIMAL_SERI = 4      # skor (skala 0–100) dibulatkan 4 desimal sebelum uji sama/lebih



def dir_seed(seed: int):
    """Lokasi checkpoint & hasil per seed. Seed utama memakai lokasi lama (hasil/, checkpoint/)."""
    if seed == SEED_LATIH:
        return CKPT_DIR, OUT_DIR
    return CKPT_DIR / f"seed_{seed}", OUT_DIR / f"seed_{seed}"


assert BATCH_PER_STEP * GRAD_ACCUM == BATCH_EFEKTIF, "batch efektif harus 8 (Tabel 3.3)"
