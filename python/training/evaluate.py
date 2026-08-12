"""Human-graded validation: baseline vs deep models (Sections 11 & 21).

    python training/evaluate.py

Scores every row of the human-graded set with
  (a) the TF-IDF baseline,
  (b) the Sentence-BERT semantic scorer,
  (c) the trained Siamese BiLSTM (if a checkpoint exists),
converts each similarity into predicted marks with the same concept-level
scorer the API uses, and reports MAE / RMSE / Pearson / Spearman against the
human marks. The JSON it writes is the ONLY source of the comparison table
shown in the UI — no metric is ever fabricated.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import CHECKPOINTS, load_dataset, save_json  # noqa: E402
from evaluation.concept_scoring import ConceptSpec, score_question  # noqa: E402
from evaluation.metrics import report  # noqa: E402
from models.lstm.siamese_bilstm import BiLstmSemanticModel  # noqa: E402
from models.semantic.baseline_tfidf import TfidfBaseline  # noqa: E402
from models.semantic.sbert_encoder import SbertEncoder  # noqa: E402


class TfidfAsSemantic:
    """Adapter so the baseline can go through the identical scoring code path."""

    def __init__(self) -> None:
        self.m = TfidfBaseline()

    def similarity(self, a: str, b: str) -> float:
        return self.m.similarity(a, b)

    def similarity_matrix(self, left, right):
        import numpy as np

        return np.array([[self.m.similarity(a, b) for b in right] for a in left], dtype="float32")


def predict(frame, semantic) -> list[float]:
    preds = []
    for _, row in frame.iterrows():
        concepts = [
            ConceptSpec(c.strip(), 1.0)
            for c in str(row.get("concepts", "")).split("|")
            if c.strip()
        ] or [ConceptSpec(row["reference_answer"][:60], 1.0)]
        s = score_question(
            number=str(row.get("question", "Q")),
            student_answer=row["student_answer"],
            reference_answer=row["reference_answer"],
            concepts=concepts,
            max_marks=float(row["max_marks"]),
            semantic=semantic,
            baseline_similarity=0.0,
        )
        preds.append(s.awarded_marks)
    return preds


def main() -> None:
    frame = load_dataset()
    human = frame["human_score"].astype(float).tolist()

    rows = [report("TF-IDF baseline (Model A)", human, predict(frame, TfidfAsSemantic()))]

    try:
        rows.append(report("Sentence-BERT (Model B)", human, predict(frame, SbertEncoder())))
    except Exception as exc:
        print(f"skipping Sentence-BERT: {exc}")

    ckpt = CHECKPOINTS / "siamese_bilstm.pt"
    if ckpt.exists():
        rows.append(report("Siamese BiLSTM (Model B)", human, predict(frame, BiLstmSemanticModel(ckpt))))
    else:
        print("no BiLSTM checkpoint — run training/train_bilstm.py first")

    for r in rows:
        print(
            f"{r['model']:28s} MAE={r['mae']:.3f} RMSE={r['rmse']:.3f} "
            f"r={r['pearson']:.3f} rho={r['spearman']:.3f}"
        )
    print("wrote", save_json("validation.json", rows))


if __name__ == "__main__":
    main()
