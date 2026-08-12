"""End-to-end DeepGrade pipeline orchestration.

Image -> preprocessing -> neural OCR -> question segmentation -> embeddings ->
BiLSTM / transformer semantic representation -> concept comparison -> scoring.
Each arrow below maps to one call in `evaluate_booklet`.
"""

from __future__ import annotations

import logging
import uuid
from typing import List, Optional, Sequence, Tuple

from evaluation.concept_scoring import ConceptSpec, score_question
from evaluation.diagram_detect import DiagramDetector
from evaluation.segmentation import AnswerSegment, normalise, segment_lines, segment_transcript
from models.lstm.siamese_bilstm import BiLstmSemanticModel
from models.ocr.trocr_engine import OcrUnavailable, TrOcrEngine
from models.semantic.baseline_tfidf import TfidfBaseline
from models.semantic.sbert_encoder import SbertEncoder
from preprocessing.image_prep import load_pages, preprocess_page, segment_lines as segment_page_lines
from preprocessing.image_prep import to_png_data_url

log = logging.getLogger(__name__)


class Pipeline:
    def __init__(self, bilstm_checkpoint: str = "models/checkpoints/siamese_bilstm.pt"):
        self.ocr = TrOcrEngine()
        self.sbert = SbertEncoder()
        self.bilstm = BiLstmSemanticModel(bilstm_checkpoint)
        self.baseline = TfidfBaseline()
        self.diagrams = DiagramDetector()

    # ---------------------------------------------------------------- OCR ---
    def read_booklet(self, uploads: Sequence[Tuple[str, bytes]]):
        pages, ocr_lines, warnings = [], [], []
        page_no = 0
        for filename, data in uploads:
            for raw in load_pages(data, filename):
                page_no += 1
                gray = preprocess_page(raw)
                pages.append(gray)
                regions = segment_page_lines(gray, page_no)
                if not regions:
                    warnings.append(f"Page {page_no}: no text lines detected.")
                    continue
                try:
                    ocr_lines.extend(self.ocr.read_lines(regions))
                except OcrUnavailable as exc:
                    raise
                except Exception as exc:  # inference error on one page only
                    log.exception("OCR failed on page %s", page_no)
                    warnings.append(f"Page {page_no}: handwriting recognition failed ({exc}).")
        return pages, ocr_lines, warnings

    # ----------------------------------------------------------- Evaluate ---
    def evaluate_booklet(
        self,
        questions,
        uploads: Sequence[Tuple[str, bytes]],
        semantic_model: str = "sentence_transformer",
        transcript: str = "",
    ):
        warnings: List[str] = []
        pages, ocr_lines, ocr_warnings = ([], [], [])
        if uploads:
            try:
                pages, ocr_lines, ocr_warnings = self.read_booklet(uploads)
            except OcrUnavailable as exc:
                if not transcript.strip():
                    raise
                warnings.append(f"{exc} Using the supplied transcript instead.")
        warnings.extend(ocr_warnings)

        expected = [q.number for q in questions]
        segments = segment_lines(ocr_lines, expected) if ocr_lines else {}
        if transcript.strip():
            for k, v in segment_transcript(transcript, expected).items():
                segments.setdefault(k, v)
        if not segments:
            warnings.append(
                "No question markers were recognised. Add 'Q1', 'Q2' … markers or paste a "
                "fallback transcript with markers."
            )

        semantic, semantic_name = self._select_semantic(semantic_model, warnings)

        results = []
        total_awarded = total_max = 0.0
        for q in questions:
            key = normalise(q.number)
            seg: Optional[AnswerSegment] = segments.get(key)
            answer = seg.text if seg else ""
            reference = q.reference_answer or q.prompt
            baseline_sim = self.baseline.similarity(answer, reference)

            score = score_question(
                number=q.number,
                student_answer=answer,
                reference_answer=reference,
                concepts=[ConceptSpec(c.name, c.weight) for c in q.concepts],
                max_marks=q.max_marks,
                semantic=semantic,
                baseline_similarity=baseline_sim,
            )

            diagram_hits = []
            if seg and seg.page and pages:
                page_img = pages[min(seg.page, len(pages)) - 1]
                try:
                    diagram_hits = self.diagrams.detect(page_img, seg.page, ocr_lines)
                except Exception as exc:
                    log.warning("Diagram detection failed: %s", exc)

            results.append(
                {
                    "question_number": q.number,
                    "prompt": q.prompt,
                    "max_marks": q.max_marks,
                    "awarded_marks": score.awarded_marks,
                    "semantic_similarity": score.semantic_similarity,
                    "baseline_similarity": score.baseline_similarity,
                    "concept_coverage": score.concept_coverage,
                    "completeness": score.completeness,
                    "relevance": score.relevance,
                    "extracted_answer": answer,
                    "page": seg.page if seg else None,
                    "ocr_confidence": seg.confidence if seg else None,
                    "region_image": self._crop(pages, seg),
                    "diagram_detected": bool(diagram_hits),
                    "diagram_components": diagram_hits[0].components if diagram_hits else [],
                    "concepts": [
                        {
                            "concept": c.concept,
                            "weight": c.weight,
                            "covered": c.covered,
                            "similarity": c.similarity,
                            "evidence": c.evidence,
                        }
                        for c in score.concepts
                    ],
                    "feedback": score.feedback,
                }
            )
            total_awarded += score.awarded_marks
            total_max += q.max_marks

        return {
            "id": uuid.uuid4().hex[:12],
            "total_awarded": round(total_awarded, 1),
            "total_max": total_max,
            "percentage": round(100 * total_awarded / total_max, 1) if total_max else 0.0,
            "ocr_model": self.ocr.model_name if ocr_lines else "manual transcript",
            "semantic_model": semantic_name,
            "sequence_model": "Siamese BiLSTM (attention pooled)"
            if semantic_model == "siamese_bilstm"
            else "Transformer encoder (12-head self-attention)",
            "pages": len(pages),
            "warnings": warnings,
            "questions": results,
        }

    # ------------------------------------------------------------ helpers ---
    def _select_semantic(self, requested: str, warnings: List[str]):
        if requested == "siamese_bilstm":
            if self.bilstm.available:
                return self.bilstm, "Siamese BiLSTM (trained in-house)"
            warnings.append(
                "No BiLSTM checkpoint found (train it with training/train_bilstm.py); "
                "falling back to the transformer sentence encoder."
            )
        return self.sbert, f"Sentence-BERT ({self.sbert.model_name})"

    @staticmethod
    def _crop(pages, seg: Optional[AnswerSegment]) -> Optional[str]:
        if not seg or not seg.page or not pages:
            return None
        page = pages[min(seg.page, len(pages)) - 1]
        return to_png_data_url(page)
