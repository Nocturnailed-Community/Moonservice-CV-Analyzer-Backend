"""Sentence transformer, dipakai oleh ekstraksi, training, dan vector store."""
import threading

import numpy as np

from . import config

_model = None
_lock = threading.Lock()


def get():
    global _model
    with _lock:
        if _model is None:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer(config.EMBED_MODEL, device=config.EMBED_DEVICE)
        return _model


def encode(texts: list[str]) -> np.ndarray:
    """Vektor ter-normalisasi, shape (n, dim)."""
    model = get()
    with _lock:
        return model.encode([config.EMBED_PREFIX + t for t in texts], normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def chunks(text: str, words: int = 60) -> list[str]:
    """Potongan pendek agar tidak terpotong batas token model."""
    out, buf, n = [], [], 0
    for line in text.splitlines():
        tokens = line.split()
        for i in range(0, len(tokens), words):
            part = tokens[i:i + words]
            if buf and n + len(part) > words:
                out.append(" ".join(buf)); buf, n = [], 0
            buf += part; n += len(part)
    if buf:
        out.append(" ".join(buf))
    return out or [text[:500]]
