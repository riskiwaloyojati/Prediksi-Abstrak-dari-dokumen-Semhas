from __future__ import annotations

import json
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np


def buka_pdf(path):
    """Buka PDF dengan PyMuPDF (nama modul baru `pymupdf`, cadangan nama lama `fitz`)."""
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf
    return pymupdf.open(path)


def hash_berkas(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def simpan_json(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def baca_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def info_lingkungan() -> dict:
    """Spesifikasi GPU dan versi pustaka — dilaporkan di Bab IV (Subbab 3.5.1)."""
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "sistem_operasi": f"{platform.system()} {platform.release()} ({platform.version()})"}
    for nama in ["torch", "transformers", "sentencepiece", "huggingface_hub", "pymupdf",
                 "rouge_score", "bert_score", "numpy", "pandas", "sklearn"]:
        try:
            m = __import__(nama)
            info[nama] = getattr(m, "__version__", getattr(m, "VersionBind", "ada"))
        except ImportError:
            info[nama] = None
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = p.name
            info["gpu_memori_GB"] = round(p.total_memory / 1024**3, 1)
            info["cuda"] = torch.version.cuda
        else:
            info["gpu"] = None
    except ImportError:
        pass
    return info
