"""Image preprocessing for scanned handwritten answer booklets.

Stage 1 of the pipeline: PDF/image -> clean, deskewed, binarised page arrays
and text-line crops that are fed to the neural OCR model.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import List

import cv2
import numpy as np
from PIL import Image


@dataclass
class LineRegion:
    """A detected text line on a page."""

    page: int
    index: int
    box: tuple[int, int, int, int]  # x, y, w, h
    image: np.ndarray = field(repr=False)


def load_pages(data: bytes, filename: str, dpi: int = 200) -> List[np.ndarray]:
    """Decode a PDF or image upload into a list of RGB page arrays."""
    name = filename.lower()
    if name.endswith(".pdf"):
        import fitz  # PyMuPDF

        pages: List[np.ndarray] = []
        with fitz.open(stream=data, filetype="pdf") as doc:
            if doc.page_count == 0:
                raise ValueError("The PDF contains no pages.")
            for page in doc:
                pix = page.get_pixmap(dpi=dpi)
                img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, pix.n
                )
                pages.append(cv2.cvtColor(img, cv2.COLOR_RGBA2RGB) if pix.n == 4 else img.copy())
        return pages

    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as exc:  # unreadable / corrupt upload
        raise ValueError(f"Could not decode image '{filename}': {exc}") from exc
    return [np.array(img)]


def deskew(gray: np.ndarray) -> np.ndarray:
    """Estimate and correct page skew using the minimum-area rectangle of ink."""
    inv = cv2.bitwise_not(gray)
    coords = cv2.findNonZero(cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
    if coords is None:
        return gray
    angle = cv2.minAreaRect(coords)[-1]
    angle = -(90 + angle) if angle < -45 else -angle
    if abs(angle) < 0.2 or abs(angle) > 15:
        return gray
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)


def preprocess_page(page: np.ndarray) -> np.ndarray:
    """Grayscale -> denoise -> illumination normalisation -> deskew."""
    gray = cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, h=7)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    gray = cv2.divide(gray, background, scale=255)
    return deskew(gray)


def segment_lines(gray: np.ndarray, page_no: int, min_height: int = 18) -> List[LineRegion]:
    """Group ink pixels into text lines with morphological dilation + contours."""
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 15
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(gray.shape[1] // 40, 15), 3))
    dilated = cv2.dilate(binary, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = [cv2.boundingRect(c) for c in contours]
    boxes = [b for b in boxes if b[3] >= min_height and b[2] >= gray.shape[1] * 0.06]
    boxes.sort(key=lambda b: b[1])

    regions: List[LineRegion] = []
    for i, (x, y, w, h) in enumerate(boxes):
        pad = 4
        crop = gray[max(y - pad, 0) : y + h + pad, max(x - pad, 0) : x + w + pad]
        if crop.size == 0:
            continue
        regions.append(LineRegion(page=page_no, index=i, box=(x, y, w, h), image=crop))
    return regions


def to_png_data_url(gray: np.ndarray, max_width: int = 900) -> str:
    """Encode a crop as a base64 PNG data URL for the results page."""
    import base64

    img = gray
    if img.shape[1] > max_width:
        scale = max_width / img.shape[1]
        img = cv2.resize(img, (max_width, int(img.shape[0] * scale)))
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
