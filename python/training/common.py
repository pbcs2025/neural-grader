"""Shared training utilities: datasets, loaders, loops, metrics, plots."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.metrics import mae, rmse, correlations  # noqa: E402
from models.lstm.siamese_bilstm import ModelConfig, SiameseSimilarity  # noqa: E402
from models.lstm.vocab import Vocabulary  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets"
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT.parent / "models" / "checkpoints"


class PairDataset(Dataset):
    """(reference answer, student answer, human similarity in [0,1]) triples."""

    def __init__(self, frame: pd.DataFrame, vocab: Vocabulary, max_len: int = 64):
        self.a = [vocab.encode(t, max_len) for t in frame["reference_answer"]]
        self.b = [vocab.encode(t, max_len) for t in frame["student_answer"]]
        self.y = (frame["human_score"] / frame["max_marks"]).clip(0, 1).to_numpy("float32")

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return (
            torch.tensor(self.a[i], dtype=torch.long),
            torch.tensor(self.b[i], dtype=torch.long),
            torch.tensor(self.y[i]),
        )


def load_dataset(name: str = "short_answer_grading.csv") -> pd.DataFrame:
    path = DATA / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Place a short-answer grading CSV with columns "
            "question, reference_answer, student_answer, human_score, max_marks, concepts."
        )
    frame = pd.read_csv(path)
    required = {"reference_answer", "student_answer", "human_score", "max_marks"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return frame.dropna(subset=list(required)).reset_index(drop=True)


def split(frame: pd.DataFrame, val_ratio: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(frame))
    cut = max(int(len(frame) * (1 - val_ratio)), 1)
    return frame.iloc[idx[:cut]].reset_index(drop=True), frame.iloc[idx[cut:]].reset_index(drop=True)


def build_optimizer(model: torch.nn.Module, name: str, lr: float, weight_decay: float):
    """Module 2: mini-batch GD variants. weight_decay == L2 regularisation."""
    name = name.lower()
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    if name == "rmsprop":
        return torch.optim.RMSprop(model.parameters(), lr=lr, alpha=0.99, weight_decay=weight_decay)
    return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 16
    lr: float = 1e-3
    optimizer: str = "adam"
    weight_decay: float = 0.0
    seed: int = 42


@dataclass
class History:
    train_loss: List[float]
    val_loss: List[float]
    val_mae: float
    val_rmse: float
    val_pearson: float
    val_spearman: float

    def to_dict(self) -> Dict:
        return {
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "val_mae": self.val_mae,
            "val_rmse": self.val_rmse,
            "val_pearson": self.val_pearson,
            "val_spearman": self.val_spearman,
        }


def train_model(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    frame: pd.DataFrame,
    vocab: Vocabulary,
    device: str | None = None,
) -> Tuple[SiameseSimilarity, History]:
    torch.manual_seed(train_cfg.seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    tr, va = split(frame, seed=train_cfg.seed)
    train_loader = DataLoader(
        PairDataset(tr, vocab, model_cfg.max_len), batch_size=train_cfg.batch_size, shuffle=True
    )
    val_loader = DataLoader(PairDataset(va, vocab, model_cfg.max_len), batch_size=32)

    model = SiameseSimilarity(model_cfg).to(device)
    optim = build_optimizer(model, train_cfg.optimizer, train_cfg.lr, train_cfg.weight_decay)
    loss_fn = torch.nn.MSELoss()

    train_losses, val_losses = [], []
    for _ in range(train_cfg.epochs):
        model.train()
        running = 0.0
        for a, b, y in train_loader:  # mini-batch gradient descent
            a, b, y = a.to(device), b.to(device), y.to(device)
            optim.zero_grad()
            pred, _, _ = model(a, b)          # forward propagation
            loss = loss_fn(pred, y)
            loss.backward()                    # backpropagation
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            running += loss.item() * len(y)
        train_losses.append(running / max(len(train_loader.dataset), 1))

        model.eval()
        preds, targets, vloss = [], [], 0.0
        with torch.inference_mode():
            for a, b, y in val_loader:
                a, b, y = a.to(device), b.to(device), y.to(device)
                pred, _, _ = model(a, b)
                vloss += loss_fn(pred, y).item() * len(y)
                preds += pred.cpu().tolist()
                targets += y.cpu().tolist()
        val_losses.append(vloss / max(len(val_loader.dataset), 1))

    pearson, spearman = correlations(targets, preds)
    history = History(
        train_loss=train_losses,
        val_loss=val_losses,
        val_mae=mae(targets, preds),
        val_rmse=rmse(targets, preds),
        val_pearson=pearson,
        val_spearman=spearman,
    )
    return model, history


def save_json(name: str, payload) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def plot_curves(histories: Dict[str, History], title: str, filename: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    RESULTS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, h in histories.items():
        ax.plot(h.train_loss, label=f"{name} · train")
        ax.plot(h.val_loss, "--", label=f"{name} · val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE loss")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = RESULTS / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
