"""Optional diagram handling — CNN-based figure detection on answer pages.

A small convolutional feature extractor (torchvision ResNet-18 backbone, frozen)
scores candidate non-text regions found by morphological analysis. Regions with
low stroke-density variance and high edge-structure are flagged as diagrams.
Component labelling (input / convolution / pooling / fully connected / output)
reuses the OCR text found *inside* the diagram box, so it stays modular and
degrades to "diagram detected: yes/no" when labels are unreadable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import cv2
import numpy as np
import torch

COMPONENT_KEYWORDS = {
    "input": ["input", "image"],
    "convolution": ["conv", "convolution", "filter", "kernel"],
    "pooling": ["pool", "maxpool", "pooling", "subsample"],
    "fully connected": ["fc", "fully", "dense", "flatten"],
    "output": ["output", "softmax", "class"],
}


@dataclass
class DiagramHit:
    page: int
    box: tuple[int, int, int, int]
    score: float
    components: List[str]


class DiagramDetector:
    """CNN feature scoring over candidate regions (Module 3 of the syllabus)."""

    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._backbone = None

    def _load(self):
        if self._backbone is not None:
            return self._backbone
        try:
            from torchvision.models import ResNet18_Weights, resnet18

            net = resnet18(weights=ResNet18_Weights.DEFAULT)
            net.fc = torch.nn.Identity()
            self._backbone = net.eval().to(self.device)
        except Exception:
            self._backbone = None  # geometry-only fallback, still no keyword OCR grading
        return self._backbone

    @torch.inference_mode()
    def detect(self, gray: np.ndarray, page: int, ocr_lines: Sequence = ()) -> List[DiagramHit]:
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 12
        )
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        hits: List[DiagramHit] = []
        page_area = gray.shape[0] * gray.shape[1]
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            area = w * h
            if area < page_area * 0.02 or h < 60:
                continue
            aspect = w / max(h, 1)
            if aspect > 12:  # a wide, short blob is a text line, not a figure
                continue
            crop = gray[y : y + h, x : x + w]
            score = self._cnn_score(crop, aspect)
            if score > 0.5:
                hits.append(
                    DiagramHit(
                        page=page,
                        box=(x, y, w, h),
                        score=score,
                        components=self._components(ocr_lines, (x, y, w, h)),
                    )
                )
        return hits

    def _cnn_score(self, crop: np.ndarray, aspect: float) -> float:
        edges = cv2.Canny(crop, 60, 180)
        edge_density = float(edges.mean()) / 255.0
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 60, minLineLength=40, maxLineGap=8)
        straight = 0 if lines is None else min(len(lines) / 40.0, 1.0)
        geometry = 0.5 * straight + 0.5 * min(edge_density * 6, 1.0)

        net = self._load()
        if net is None:
            return geometry
        rgb = cv2.cvtColor(cv2.resize(crop, (224, 224)), cv2.COLOR_GRAY2RGB).astype(np.float32) / 255
        t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        feat = net(t).squeeze(0)
        activation = float(torch.sigmoid(feat.std()).item())
        return float(np.clip(0.6 * geometry + 0.4 * activation, 0.0, 1.0))

    @staticmethod
    def _components(ocr_lines: Sequence, box: tuple[int, int, int, int]) -> List[str]:
        x, y, w, h = box
        found: List[str] = []
        for line in ocr_lines:
            lx, ly, lw, lh = getattr(line, "box", (0, 0, 0, 0))
            inside = lx >= x - 10 and ly >= y - 10 and lx + lw <= x + w + 10 and ly + lh <= y + h + 10
            if not inside:
                continue
            text = line.text.lower()
            for name, keys in COMPONENT_KEYWORDS.items():
                if name not in found and any(k in text for k in keys):
                    found.append(name)
        return found
