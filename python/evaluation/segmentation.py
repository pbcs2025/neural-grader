"""Stage 4 — question segmentation.

Splits the OCR line stream into question-wise answers using detected question
markers (Q1, 1., Ans 2, Question 3 …) plus the scheme's declared question
numbers. Falls back to (a) a user-supplied transcript with markers, and
(b) even distribution of lines across questions when no marker is found.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

MARKER_RE = re.compile(
    r"^\s*(?:ans(?:wer)?\s*)?(?:q(?:ues(?:tion)?)?\s*)?[\.\)]?\s*(\d{1,2})\s*[\.\):\-]?\s*$",
    re.IGNORECASE,
)
INLINE_RE = re.compile(r"^\s*(?:ans(?:wer)?\s*)?q(?:ues(?:tion)?)?\s*[\.\)]?\s*(\d{1,2})\b", re.I)


@dataclass
class AnswerSegment:
    number: str
    text: str = ""
    page: int | None = None
    confidence: float | None = None
    line_indices: List[int] = field(default_factory=list)


def _marker(line: str) -> str | None:
    m = MARKER_RE.match(line)
    if m:
        return f"Q{int(m.group(1))}"
    m = INLINE_RE.match(line)
    if m:
        return f"Q{int(m.group(1))}"
    return None


def _strip_marker(line: str) -> str:
    return INLINE_RE.sub("", line).strip(" .:)-")


def normalise(number: str) -> str:
    digits = re.findall(r"\d+", number)
    return f"Q{int(digits[0])}" if digits else number.strip().upper()


def segment_lines(lines: Sequence, expected: Sequence[str]) -> Dict[str, AnswerSegment]:
    """`lines` are OcrLine-like objects with .text, .page, .confidence."""
    wanted = [normalise(q) for q in expected]
    segments: Dict[str, AnswerSegment] = {}
    current: AnswerSegment | None = None

    for i, line in enumerate(lines):
        marker = _marker(line.text)
        if marker and marker in wanted:
            current = AnswerSegment(number=marker, page=line.page)
            segments[marker] = current
            remainder = _strip_marker(line.text)
            if remainder:
                current.text = remainder
            continue
        if current is None:
            continue
        current.text = (current.text + " " + line.text).strip()
        current.line_indices.append(i)
        if current.confidence is None:
            current.confidence = line.confidence
        else:
            current.confidence = (current.confidence + line.confidence) / 2

    if not segments and lines:
        segments = _even_split(lines, wanted)
    return segments


def _even_split(lines: Sequence, wanted: Sequence[str]) -> Dict[str, AnswerSegment]:
    """Fallback when no question marker was recognised in the booklet."""
    if not wanted:
        return {}
    chunk = max(len(lines) // len(wanted), 1)
    out: Dict[str, AnswerSegment] = {}
    for i, number in enumerate(wanted):
        part = lines[i * chunk : (i + 1) * chunk] if i < len(wanted) - 1 else lines[i * chunk :]
        if not part:
            continue
        confs = [p.confidence for p in part if p.confidence is not None]
        out[number] = AnswerSegment(
            number=number,
            text=" ".join(p.text for p in part).strip(),
            page=part[0].page,
            confidence=sum(confs) / len(confs) if confs else None,
            line_indices=list(range(i * chunk, i * chunk + len(part))),
        )
    return out


def segment_transcript(text: str, expected: Sequence[str]) -> Dict[str, AnswerSegment]:
    """Manual-fallback path: split a pasted transcript on question markers."""

    class _L:
        def __init__(self, t: str):
            self.text, self.page, self.confidence = t, None, None

    lines = [_L(l) for l in text.splitlines() if l.strip()]
    return segment_lines(lines, expected)
