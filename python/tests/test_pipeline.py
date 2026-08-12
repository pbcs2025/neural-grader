"""Smoke tests: pytest tests/ (from python/). No network or GPU required."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from evaluation.concept_scoring import ConceptSpec, score_question
from evaluation.metrics import mae, rmse
from evaluation.segmentation import segment_transcript
from models.lstm.siamese_bilstm import ModelConfig, SiameseSimilarity
from models.lstm.vocab import Vocabulary
from models.semantic.baseline_tfidf import TfidfBaseline


class DummySemantic:
    """Deterministic stand-in so tests never download checkpoints."""

    def similarity(self, a: str, b: str) -> float:
        ta, tb = set(a.lower().split()), set(b.lower().split())
        return len(ta & tb) / max(len(ta | tb), 1)

    def similarity_matrix(self, left, right):
        return np.array([[self.similarity(a, b) for b in right] for a in left], dtype="float32")


def test_segmentation_uses_question_markers():
    segs = segment_transcript("Q1\nforward pass then loss\nQ2\nconvolution and pooling", ["Q1", "Q2"])
    assert set(segs) == {"Q1", "Q2"}
    assert "convolution" in segs["Q2"].text


def test_concept_scoring_is_bounded_and_explainable():
    result = score_question(
        "Q1",
        "forward propagation computes output then loss is calculated and weights are updated",
        "forward propagation loss calculation weight update learning rate",
        [ConceptSpec("forward propagation", 2), ConceptSpec("learning rate", 1)],
        10,
        DummySemantic(),
        0.5,
    )
    assert 0 <= result.awarded_marks <= 10
    assert len(result.concepts) == 2
    assert result.feedback


def test_empty_answer_scores_zero():
    result = score_question("Q1", "", "reference", [ConceptSpec("a", 1)], 10, DummySemantic(), 0.0)
    assert result.awarded_marks == 0.0


def test_tfidf_baseline_range():
    m = TfidfBaseline()
    assert m.similarity("", "text") == 0.0
    assert 0.0 <= m.similarity("neural network", "neural networks learn") <= 1.0


def test_siamese_forward_pass_shapes():
    vocab = Vocabulary.build(["forward propagation and loss", "convolution pooling layer"])
    cfg = ModelConfig(vocab_size=len(vocab), embed_dim=32, hidden_dim=32, max_len=16)
    model = SiameseSimilarity(cfg)
    a = torch.tensor([vocab.encode("forward propagation", 16)] * 2)
    b = torch.tensor([vocab.encode("loss calculation", 16)] * 2)
    score, cos, (attn_a, _) = model(a, b)
    assert score.shape == (2,) and cos.shape == (2,)
    assert attn_a.shape == (2, 16)
    assert float(score.min()) >= 0.0 and float(score.max()) <= 1.0


def test_metrics():
    assert mae([1, 2], [1, 2]) == 0.0
    assert rmse([0, 0], [1, 1]) == 1.0
