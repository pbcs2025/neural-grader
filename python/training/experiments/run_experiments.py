"""Experiments 6-7 + overfitting analysis (optimizers, regularisation, tuning).

    python training/experiments/run_experiments.py
Writes JSON metrics and loss-curve PNGs into training/results/.
"""

from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import TrainConfig, load_dataset, plot_curves, save_json, train_model  # noqa: E402
from models.lstm.siamese_bilstm import ModelConfig  # noqa: E402
from models.lstm.vocab import Vocabulary  # noqa: E402


def main() -> None:
    frame = load_dataset()
    vocab = Vocabulary.build(list(frame.reference_answer) + list(frame.student_answer))
    base = dict(vocab_size=len(vocab), hidden_dim=128, embed_dim=128)
    summary = {}

    # Experiment 4/5 + 19 — regularisation and overfitting analysis.
    reg_runs = {
        "no regularisation": (ModelConfig(**base, dropout=0.0, use_batchnorm=False), 0.0),
        "dropout 0.3": (ModelConfig(**base, dropout=0.3, use_batchnorm=False), 0.0),
        "dropout + L2 1e-4": (ModelConfig(**base, dropout=0.3, use_batchnorm=False), 1e-4),
        "dropout + L2 + batchnorm": (ModelConfig(**base, dropout=0.3, use_batchnorm=True), 1e-4),
    }
    histories = {}
    for name, (mcfg, wd) in reg_runs.items():
        _, h = train_model(mcfg, TrainConfig(epochs=50, weight_decay=wd), frame, vocab)
        histories[name] = h
        summary[name] = h.to_dict()
        print(f"{name:26s} val MAE={h.val_mae:.4f} RMSE={h.val_rmse:.4f}")
    plot_curves(histories, "Regularisation: train vs validation loss", "exp5_regularisation.png")

    # Experiment 6 — optimizer comparison.
    opt_hist = {}
    for opt in ("sgd", "rmsprop", "adam"):
        _, h = train_model(
            ModelConfig(**base, dropout=0.3),
            TrainConfig(epochs=50, optimizer=opt, weight_decay=1e-4),
            frame,
            vocab,
        )
        opt_hist[opt] = h
        summary[f"optimizer::{opt}"] = h.to_dict()
        print(f"optimizer {opt:8s} val MAE={h.val_mae:.4f} pearson={h.val_pearson:.3f}")
    plot_curves(opt_hist, "Experiment 6 — SGD vs RMSProp vs Adam", "exp6_optimizers.png")

    # Experiment 7 — hyperparameter tuning grid.
    grid = product((3e-4, 1e-3), (8, 16), (64, 128), (0.2, 0.4))
    for lr, bs, hidden, drop in grid:
        _, h = train_model(
            ModelConfig(vocab_size=len(vocab), hidden_dim=hidden, embed_dim=128, dropout=drop),
            TrainConfig(epochs=35, lr=lr, batch_size=bs, weight_decay=1e-4),
            frame,
            vocab,
        )
        key = f"tune::lr{lr}_bs{bs}_h{hidden}_do{drop}"
        summary[key] = h.to_dict()
        print(f"{key:38s} val MAE={h.val_mae:.4f}")

    path = save_json("experiments.json", summary)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
