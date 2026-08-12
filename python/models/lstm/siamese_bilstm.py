"""Model B — Siamese sequence encoder for semantic answer similarity (PyTorch).

Syllabus coverage:
  Module 1: shallow/deep feed-forward head, forward propagation, backprop,
            activation functions (ReLU / tanh / sigmoid output).
  Module 2: dropout, L2 regularisation (weight decay), batch normalisation,
            mini-batch gradient descent, SGD+momentum / RMSProp / Adam.
  Module 4: word embeddings, RNN / LSTM / GRU, bidirectional sequence modelling.

Architecture
    tokens -> Embedding -> [LSTM | BiLSTM | GRU] -> attention/mean pooling
           -> BatchNorm -> Dropout -> Linear projection  ==> semantic vector

Both branches share weights (Siamese). The similarity head consumes
[|u-v| ; u*v ; cos(u,v)] and predicts a similarity score in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Literal, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .vocab import Vocabulary

CellType = Literal["rnn", "lstm", "gru"]


@dataclass
class ModelConfig:
    vocab_size: int = 20000
    embed_dim: int = 128
    hidden_dim: int = 128
    num_layers: int = 1
    cell: CellType = "lstm"
    bidirectional: bool = True
    dropout: float = 0.3
    use_batchnorm: bool = True
    use_attention: bool = True
    max_len: int = 64


class AttentionPool(nn.Module):
    """Additive (Bahdanau-style) attention pooling over time steps."""

    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.score(torch.tanh(hidden)).squeeze(-1)          # (B, T)
        logits = logits.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(logits, dim=-1).nan_to_num(0.0)      # explainability
        pooled = torch.bmm(weights.unsqueeze(1), hidden).squeeze(1)  # (B, H)
        return pooled, weights


class SequenceEncoder(nn.Module):
    """Shared Siamese branch: embeddings -> recurrent stack -> pooled vector."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.embed_dim, padding_idx=0)
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cfg.cell]
        self.rnn = rnn_cls(
            cfg.embed_dim,
            cfg.hidden_dim,
            num_layers=cfg.num_layers,
            batch_first=True,
            bidirectional=cfg.bidirectional,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        out_dim = cfg.hidden_dim * (2 if cfg.bidirectional else 1)
        self.pool = AttentionPool(out_dim) if cfg.use_attention else None
        self.norm = nn.BatchNorm1d(out_dim) if cfg.use_batchnorm else nn.Identity()
        self.dropout = nn.Dropout(cfg.dropout)
        self.project = nn.Linear(out_dim, out_dim)
        self.out_dim = out_dim

    def forward(self, tokens: torch.Tensor):
        mask = tokens.ne(0)
        emb = self.dropout(self.embedding(tokens))
        hidden, _ = self.rnn(emb)
        if self.pool is not None:
            pooled, attn = self.pool(hidden, mask)
        else:
            lengths = mask.sum(1, keepdim=True).clamp(min=1)
            pooled = (hidden * mask.unsqueeze(-1)).sum(1) / lengths
            attn = mask.float() / lengths
        pooled = self.norm(pooled) if self.training or tokens.size(0) > 1 else pooled
        vec = torch.tanh(self.project(self.dropout(pooled)))
        return F.normalize(vec, dim=-1), attn


class SiameseSimilarity(nn.Module):
    """Twin encoder + similarity head trained with MSE on human similarity."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = SequenceEncoder(cfg)
        d = self.encoder.out_dim
        self.head = nn.Sequential(
            nn.Linear(2 * d + 1, d),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 1),
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor):
        u, attn_a = self.encoder(a)
        v, attn_b = self.encoder(b)
        cos = (u * v).sum(-1, keepdim=True)
        feats = torch.cat([(u - v).abs(), u * v, cos], dim=-1)
        score = torch.sigmoid(self.head(feats)).squeeze(-1)
        return score, cos.squeeze(-1), (attn_a, attn_b)


class BiLstmSemanticModel:
    """Inference wrapper used by the API when 'siamese_bilstm' is selected."""

    def __init__(self, checkpoint: str | Path, device: Optional[str] = None):
        self.checkpoint = Path(checkpoint)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[SiameseSimilarity] = None
        self.vocab: Optional[Vocabulary] = None

    @property
    def available(self) -> bool:
        return self.checkpoint.exists()

    def load(self) -> None:
        if self.model is not None:
            return
        if not self.available:
            raise FileNotFoundError(
                f"No BiLSTM checkpoint at {self.checkpoint}. "
                "Train one with: python training/train_bilstm.py"
            )
        blob = torch.load(self.checkpoint, map_location=self.device)
        cfg = ModelConfig(**blob["config"])
        self.vocab = Vocabulary(blob["vocab"])
        self.model = SiameseSimilarity(cfg).to(self.device)
        self.model.load_state_dict(blob["state_dict"])
        self.model.eval()

    def _batch(self, texts: Sequence[str]) -> torch.Tensor:
        assert self.vocab is not None and self.model is not None
        ids = [self.vocab.encode(t, self.model.cfg.max_len) for t in texts]
        return torch.tensor(ids, dtype=torch.long, device=self.device)

    @torch.inference_mode()
    def similarity(self, a: str, b: str) -> float:
        self.load()
        if not a.strip() or not b.strip():
            return 0.0
        score, _, _ = self.model(self._batch([a]), self._batch([b]))
        return float(score.clamp(0, 1).item())

    @torch.inference_mode()
    def similarity_matrix(self, left: List[str], right: List[str]) -> np.ndarray:
        self.load()
        out = np.zeros((len(left), len(right)), dtype=np.float32)
        for i, a in enumerate(left):
            for j, b in enumerate(right):
                out[i, j] = self.similarity(a, b)
        return out

    @torch.inference_mode()
    def attention(self, text: str) -> list[float]:
        """Per-token attention weights, used for explainability in the report."""
        self.load()
        _, attn = self.model.encoder(self._batch([text]))
        return attn.squeeze(0).cpu().tolist()


def save_checkpoint(model: SiameseSimilarity, vocab: Vocabulary, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": asdict(model.cfg),
            "vocab": vocab.itos,
        },
        path,
    )
