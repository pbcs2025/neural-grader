"""Deep-learning handwriting recognition (Stage 2).

Uses TrOCR (`microsoft/trocr-base-handwritten`): a CNN/ViT visual encoder plus a
transformer decoder, trained on IAM handwriting. No Tesseract, no regex OCR, no
handcrafted template matching.

If the checkpoint cannot be downloaded (offline lab machine), the engine raises a
clear `OcrUnavailable` error; the API converts it into a user-facing message and
the UI offers the manual-transcript fallback. It never silently degrades into
keyword matching.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
from PIL import Image

log = logging.getLogger(__name__)

DEFAULT_MODEL = "microsoft/trocr-base-handwritten"
SMALL_MODEL = "microsoft/trocr-small-handwritten"  # CPU-friendly fallback


class OcrUnavailable(RuntimeError):
    """Raised when the neural OCR checkpoint cannot be loaded."""


@dataclass
class OcrLine:
    page: int
    index: int
    text: str
    confidence: float
    box: tuple[int, int, int, int]


class TrOcrEngine:
    """Lazy-loaded TrOCR wrapper with batched CPU/GPU inference."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: Optional[str] = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = None
        self._model = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        for name in (self.model_name, SMALL_MODEL):
            try:
                self._processor = TrOCRProcessor.from_pretrained(name)
                self._model = VisionEncoderDecoderModel.from_pretrained(name).to(self.device)
                self._model.eval()
                self.model_name = name
                log.info("Loaded neural OCR model %s on %s", name, self.device)
                return
            except Exception as exc:  # network / memory failure
                log.warning("Could not load OCR model %s: %s", name, exc)
        raise OcrUnavailable(
            "Neural OCR model could not be loaded. Download "
            f"'{DEFAULT_MODEL}' once while online, or paste a fallback transcript."
        )

    @torch.inference_mode()
    def read_lines(self, regions, batch_size: int = 8) -> List[OcrLine]:
        """Recognise a list of `LineRegion`s, keeping page, position, confidence."""
        self.load()
        out: List[OcrLine] = []
        for start in range(0, len(regions), batch_size):
            chunk = regions[start : start + batch_size]
            images = [Image.fromarray(_as_rgb(r.image)) for r in chunk]
            pixel_values = self._processor(images=images, return_tensors="pt").pixel_values.to(
                self.device
            )
            generated = self._model.generate(
                pixel_values,
                max_new_tokens=64,
                output_scores=True,
                return_dict_in_generate=True,
            )
            texts = self._processor.batch_decode(generated.sequences, skip_special_tokens=True)
            confs = _sequence_confidence(generated, len(chunk))
            for region, text, conf in zip(chunk, texts, confs):
                clean = text.strip()
                if clean:
                    out.append(
                        OcrLine(
                            page=region.page,
                            index=region.index,
                            text=clean,
                            confidence=float(conf),
                            box=region.box,
                        )
                    )
        return out


def _as_rgb(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return np.stack([arr] * 3, axis=-1)
    return arr


def _sequence_confidence(generated, batch: int) -> List[float]:
    """Mean token probability per sequence, used as an OCR confidence proxy."""
    if not getattr(generated, "scores", None):
        return [0.0] * batch
    probs = []
    stacked = torch.stack(generated.scores, dim=1).softmax(-1)  # (B, T, V)
    tokens = generated.sequences[:, -stacked.shape[1] :]
    for b in range(stacked.shape[0]):
        p = stacked[b, torch.arange(stacked.shape[1]), tokens[b]]
        probs.append(float(p.mean().clamp(0, 1)))
    return probs
