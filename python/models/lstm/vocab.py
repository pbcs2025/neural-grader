"""Vocabulary + tokenizer for the from-scratch sequence models."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, List

PAD, UNK = "<pad>", "<unk>"
TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


class Vocabulary:
    def __init__(self, itos: List[str] | None = None):
        self.itos = itos or [PAD, UNK]
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @classmethod
    def build(cls, corpus: Iterable[str], min_freq: int = 1, max_size: int = 20000):
        counter: Counter[str] = Counter()
        for text in corpus:
            counter.update(tokenize(text))
        itos = [PAD, UNK] + [
            w for w, c in counter.most_common(max_size) if c >= min_freq
        ]
        return cls(itos)

    def encode(self, text: str, max_len: int = 64) -> List[int]:
        ids = [self.stoi.get(t, 1) for t in tokenize(text)][:max_len]
        return ids + [0] * (max_len - len(ids))

    def __len__(self) -> int:
        return len(self.itos)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.itos), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))
