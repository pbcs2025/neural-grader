"""Experiment 3-5 — Siamese BiLSTM semantic model (the proposed model).

Produces `models/checkpoints/siamese_bilstm.pt`, which the API loads when the
UI's semantic-model switch is set to "Siamese BiLSTM".

    python training/train_bilstm.py --epochs 60 --dropout 0.3 --weight-decay 1e-4
"""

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
    p = argparse.ArgumentParser(description="Train the Siamese BiLSTM semantic model")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--embed", type=int, default=128)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--cell", default="lstm", choices=["rnn", "lstm", "gru"])
    p.add_argument("--dropout", type=float, default=0.3)          # Experiment 4
    p.add_argument("--weight-decay", type=float, default=1e-4)    # Experiment 5 (L2)
    p.add_argument("--no-batchnorm", action="store_true")
    p.add_argument("--no-attention", action="store_true")
    p.add_argument("--optimizer", default="adam", choices=["adam", "sgd", "rmsprop"])
    args = p.parse_args()

    frame = load_dataset()
    vocab = Vocabulary.build(list(frame.reference_answer) + list(frame.student_answer))

    model_cfg = ModelConfig(
        vocab_size=len(vocab),
        embed_dim=args.embed,
        hidden_dim=args.hidden,
        num_layers=args.layers,
        cell=args.cell,
        bidirectional=True,
        dropout=args.dropout,
        use_batchnorm=not args.no_batchnorm,
        use_attention=not args.no_attention,
    )
    train_cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        optimizer=args.optimizer,
        weight_decay=args.weight_decay,
    )

    model, history = train_model(model_cfg, train_cfg, frame, vocab)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    save_checkpoint(model, vocab, CHECKPOINTS / "siamese_bilstm.pt")
    save_json("exp3_bilstm.json", history.to_dict())
    plot_curves({"BiLSTM": history}, "Experiment 3 — Siamese BiLSTM", "exp3_bilstm_loss.png")
    print(
        f"BiLSTM  val MAE={history.val_mae:.4f}  RMSE={history.val_rmse:.4f}  "
        f"pearson={history.val_pearson:.3f}  spearman={history.val_spearman:.3f}"
    )
    print(f"checkpoint -> {CHECKPOINTS / 'siamese_bilstm.pt'}")


if __name__ == "__main__":
    main()
