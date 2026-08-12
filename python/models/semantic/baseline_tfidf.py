"""Model A — traditional (non deep learning) baseline.

TF-IDF vector space model with cosine similarity. Kept deliberately simple: its
whole purpose is to show, in the experiments and on the results page, how much
the deep semantic models improve agreement with human marks.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfBaseline:
    def __init__(self, ngram_range: tuple[int, int] = (1, 2)):
        self.ngram_range = ngram_range

    def similarity(self, a: str, b: str) -> float:
        if not a.strip() or not b.strip():
            return 0.0
        try:
            vec = TfidfVectorizer(ngram_range=self.ngram_range, sublinear_tf=True).fit([a, b])
            m = vec.transform([a, b]).toarray()
        except ValueError:  # empty vocabulary after stop-word removal
            return 0.0
        denom = np.linalg.norm(m[0]) * np.linalg.norm(m[1])
        return 0.0 if denom == 0 else float(np.clip(m[0] @ m[1] / denom, 0.0, 1.0))

    def batch_similarity(self, pairs: Sequence[tuple[str, str]]) -> List[float]:
        return [self.similarity(a, b) for a, b in pairs]
