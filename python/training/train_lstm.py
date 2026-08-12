"""Experiment 2 — plain (unidirectional) LSTM semantic similarity model."""

from __future__ import annotations

import argparse

from common import (
    CHECKPOINTS,
    TrainConfig,
    load_dataset,
    plot_curves,
    save_json,
    train_model,
)
from models.lstm.siamese_bilstm import ModelConfig, save_checkpoint
from models.lstm.vocab import Vocabulary


def main() -> None:
    p = argparse.ArgumentParser(description="Train the LSTM baseline semantic model")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--optimizer", default="adam")
    args = p.parse_args()

    frame = load_dataset()
    vocab = Vocabulary.build(list(frame.reference_answer) + list(frame.student_answer))

    model_cfg = ModelConfig(
        vocab_size=len(vocab),
        hidden_dim=args.hidden,
        cell="lstm",
        bidirectional=False,
        dropout=args.dropout,
        use_batchnorm=False,
        use_attention=False,
    )
    train_cfg = TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, optimizer=args.optimizer
    )

    model, history = train_model(model_cfg, train_cfg, frame, vocab)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    save_checkpoint(model, vocab, CHECKPOINTS / "lstm.pt")
    save_json("exp2_lstm.json", history.to_dict())
    plot_curves({"LSTM": history}, "Experiment 2 — LSTM", "exp2_lstm_loss.png")
    print(
        f"LSTM  val MAE={history.val_mae:.4f}  RMSE={history.val_rmse:.4f}  "
        f"pearson={history.val_pearson:.3f}"
    )


if __name__ == "__main__":
    main()
