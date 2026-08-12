"""Transformer sentence-embedding encoder (Sentence-BERT).

Stage 5a of the pipeline: text -> contextual sub-word embeddings -> mean-pooled
semantic vector. This is the *proposed* deep semantic representation used by
default; the Siamese BiLSTM in `models/lstm/` is the syllabus-aligned academic
model that can be selected instead from the UI.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence

import numpy as np
import torch

log = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EncoderUnavailable(RuntimeError):
    pass


class SbertEncoder:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: Optional[str] = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        except Exception as exc:
            raise EncoderUnavailable(
                f"Sentence encoder '{self.model_name}' could not be loaded: {exc}"
            ) from exc

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        self.load()
        vecs = self._model.encode(
            list(texts), convert_to_numpy=True, normalize_embeddings=True, batch_size=16
        )
        return np.atleast_2d(vecs)

    def similarity(self, a: str, b: str) -> float:
        if not a.strip() or not b.strip():
            return 0.0
        va, vb = self.encode([a, b])
        return float(np.clip(np.dot(va, vb), 0.0, 1.0))

    def similarity_matrix(self, left: List[str], right: List[str]) -> np.ndarray:
        if not left or not right:
            return np.zeros((len(left), len(right)), dtype=np.float32)
        return np.clip(self.encode(left) @ self.encode(right).T, 0.0, 1.0)
