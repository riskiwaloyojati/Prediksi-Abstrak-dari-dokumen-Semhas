"""
Tokenizer IndoBART-v2 dan format masukan/keluaran mengikuti IndoNLG.

Mengapa tidak AutoTokenizer?  config.json indobart-v2 menyebut
tokenizer_class = "IndoNLGTokenizer" (paket indobenchmark-toolkit) yang sering
gagal dimuat pada versi transformers baru. Kelas di bawah memakai berkas
sentencepiece.bpe.model yang sama dan meniru IndoNLGTokenizer:
  - ID token biasa = ID SentencePiece (tanpa offset)
  - token khusus: [javanese]=40000, [sundanese]=40001, [indonesian]=40002, <mask>=40003
  - <s>, </s>, <pad>, <unk> = ID dari model SentencePiece

Format masukan/keluaran (diperbaiki 21 Nov 2026 berdasarkan diagnosa_bug.py):
  encoder  : <s> <kalimat> </s> [indonesian]
  decoder  : [indonesian] <s> <kalimat> </s>
  label    : <s> <kalimat> </s> [indonesian]     (padding label = -100)
  generasi : decoder diawali [indonesian] <s>
Alasan: IndoBART dipralatih dengan <s> di awal urutan encoder dan target. Tanpa <s>, posisi
pertama encoder diperlakukan sebagai <s> sehingga kata pertama teks sumber 'tertelan'
(diagnosa: kata pertama benar 0/12 tanpa <s>, 11/12 dengan <s> pada model asli), dan model
membangkitkan [indonesian] <s> sebelum kata pertama. Format lama mengikuti kode fine-tuning
IndoNLG (_bart_collate_fn) yang tidak memakai <s>.
Jadi k (token khusus pada masukan) = 3, yaitu <s>, </s>, dan [indonesian].
"""
from __future__ import annotations

import config as C

KHUSUS = {"[javanese]": 40000, "[sundanese]": 40001, "[indonesian]": 40002, "<mask>": 40003}


class IndoBARTTokenizer:
    def __init__(self, spm_path: str, lowercase: bool = C.LOWERCASE):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=str(spm_path))
        self.lowercase = lowercase
        self.bos_id = self.sp.piece_to_id("<s>")
        self.eos_id = self.sp.piece_to_id("</s>")
        self.pad_id = self.sp.piece_to_id("<pad>")
        self.unk_id = self.sp.piece_to_id("<unk>")
        self.lang_id = KHUSUS[C.LANG_TOKEN]
        self.ids_khusus = set(KHUSUS.values()) | {self.bos_id, self.eos_id, self.pad_id}

    @classmethod
    def from_pretrained(cls, nama: str = C.MODEL_NAME, **kw):
        from huggingface_hub import hf_hub_download
        return cls(hf_hub_download(nama, C.SPM_FILENAME), **kw)

    # ---------------------------------------------------------------- dasar
    def _pra(self, teks: str) -> str:
        return teks.lower() if self.lowercase else teks

    def encode(self, teks: str) -> list[int]:
        """Tokenisasi TANPA token khusus (setara add_special_tokens=False)."""
        return self.sp.encode(self._pra(teks), out_type=int)

    def jumlah_token(self, teks: str) -> int:
        return len(self.encode(teks))

    def decode(self, ids) -> str:
        ids = [int(i) for i in ids if int(i) not in self.ids_khusus and int(i) >= 0]
        return self.sp.decode(ids).strip()

    def potong(self, teks: str, n: int) -> str:
        """Potong teks pada batas n token (untuk kalimat pertama yang melebihi kuota)."""
        return self.decode(self.encode(teks)[:n])

    # --------------------------------------------------------- format IndoNLG
    @property
    def k(self) -> int:
        """Jumlah token khusus yang ditambahkan pada setiap masukan encoder."""
        return len(self.ids_encoder([]))

    def ids_encoder(self, ids: list[int], maks: int = C.MAX_SOURCE_LEN) -> list[int]:
        awal, akhir = [self.bos_id], [self.eos_id, self.lang_id]
        return awal + ids[: maks - len(awal) - len(akhir)] + akhir

    def ids_decoder_dan_label(self, ids: list[int], maks_target: int):
        ids = ids[:maks_target]
        dec = [self.lang_id, self.bos_id] + ids + [self.eos_id]
        lab = [self.bos_id] + ids + [self.eos_id, self.lang_id]
        return dec, lab

    @property
    def awal_decoder(self) -> list[int]:
        """Token awal decoder saat pembangkitan: [indonesian] <s>."""
        return [self.lang_id, self.bos_id]


def periksa_konsistensi(tok: IndoBARTTokenizer, model_config) -> dict:
    """Bandingkan ID token khusus tokenizer dengan config model; hasilnya dicatat untuk Bab IV."""
    laporan = {
        "bos_id": tok.bos_id, "eos_id": tok.eos_id, "pad_id": tok.pad_id, "unk_id": tok.unk_id,
        "lang_id([indonesian])": tok.lang_id, "k": tok.k,
        "vocab_spm": tok.sp.get_piece_size(), "vocab_model": getattr(model_config, "vocab_size", None),
        "config_pad": getattr(model_config, "pad_token_id", None),
        "config_eos": getattr(model_config, "eos_token_id", None),
        "config_bos": getattr(model_config, "bos_token_id", None),
    }
    laporan["cocok"] = (laporan["config_pad"] in (None, tok.pad_id)) and (laporan["config_eos"] in (None, tok.eos_id))
    return laporan
