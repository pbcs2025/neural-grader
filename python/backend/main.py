"""DeepGrade FastAPI service.

Endpoints (nothing more — no auth, no database, no dashboards):
    GET  /api/health
    POST /api/ocr                 debug: OCR only
    POST /api/evaluate            full deep learning pipeline
    GET  /api/evaluation/{id}     re-read the last in-memory evaluation
    GET  /api/validation          human-vs-model agreement metrics

Run:  uvicorn backend.main:app --reload --port 8000   (from python/)
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.pipeline import Pipeline  # noqa: E402
from backend.schemas import EvaluationOut, SchemeIn  # noqa: E402
from models.ocr.trocr_engine import OcrUnavailable  # noqa: E402
from preprocessing.image_prep import load_pages, preprocess_page  # noqa: E402
from preprocessing.image_prep import segment_lines as segment_page_lines  # noqa: E402

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("deepgrade")

MAX_BYTES = 25 * 1024 * 1024
ALLOWED_SUFFIX = {".pdf", ".png", ".jpg", ".jpeg"}

app = FastAPI(title="DeepGrade API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = Pipeline()
_evaluations: Dict[str, dict] = {}  # in-memory only; no database by design


async def _read_upload(file: UploadFile) -> tuple[str, bytes]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIX:
        raise HTTPException(415, f"Unsupported file type '{suffix or file.filename}'. Use PDF, PNG or JPG.")
    data = await file.read()
    if not data:
        raise HTTPException(400, f"'{file.filename}' is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"'{file.filename}' exceeds the 25 MB limit.")
    return file.filename or "upload", data


@app.get("/api/health")
def health() -> dict:
    import torch

    return {
        "status": "ok",
        "ocr_model": pipeline.ocr.model_name,
        "ocr_loaded": pipeline.ocr.loaded,
        "semantic_model": pipeline.sbert.model_name,
        "bilstm_checkpoint": pipeline.bilstm.available,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


@app.post("/api/ocr")
async def ocr_only(files: List[UploadFile] = File(...)) -> dict:
    uploads = [await _read_upload(f) for f in files]
    lines, page_no = [], 0
    try:
        for name, data in uploads:
            for raw in load_pages(data, name):
                page_no += 1
                gray = preprocess_page(raw)
                for line in pipeline.ocr.read_lines(segment_page_lines(gray, page_no)):
                    lines.append(
                        {
                            "page": line.page,
                            "text": line.text,
                            "confidence": round(line.confidence, 3),
                            "box": line.box,
                        }
                    )
    except OcrUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"pages": page_no, "model": pipeline.ocr.model_name, "lines": lines}


@app.post("/api/evaluate", response_model=EvaluationOut)
async def evaluate(
    scheme: str = Form(...),
    booklet: List[UploadFile] = File(default=[]),
    reference: UploadFile | None = File(default=None),
) -> EvaluationOut:
    try:
        parsed = SchemeIn.model_validate(json.loads(scheme))
    except json.JSONDecodeError as exc:
        raise HTTPException(400, f"Marking scheme is not valid JSON: {exc}") from exc
    except ValidationError as exc:
        raise HTTPException(422, f"Invalid marking scheme: {exc.errors()[0]['msg']}") from exc

    uploads = [await _read_upload(f) for f in booklet if f and f.filename]
    if not uploads and not parsed.transcript.strip():
        raise HTTPException(400, "Upload an answer booklet or paste a fallback transcript.")

    # A reference file is optional: typed reference answers take priority.
    if reference is not None and reference.filename:
        name, data = await _read_upload(reference)
        if not any(q.reference_answer.strip() for q in parsed.questions):
            try:
                ref_lines = []
                for raw in load_pages(data, name):
                    gray = preprocess_page(raw)
                    ref_lines.extend(pipeline.ocr.read_lines(segment_page_lines(gray, 1)))
                joined = " ".join(l.text for l in ref_lines)
                for q in parsed.questions:
                    q.reference_answer = joined
            except OcrUnavailable as exc:
                raise HTTPException(503, str(exc)) from exc

    if not any(q.reference_answer.strip() or q.prompt.strip() for q in parsed.questions):
        raise HTTPException(400, "Provide a reference answer or a question prompt to compare against.")

    try:
        result = pipeline.evaluate_booklet(
            questions=parsed.questions,
            uploads=uploads,
            semantic_model=parsed.semantic_model,
            transcript=parsed.transcript,
        )
    except OcrUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # never crash with an unhandled exception
        log.exception("Evaluation failed")
        raise HTTPException(500, f"Evaluation failed: {exc}") from exc

    result["human_validation"] = _validation_metrics()
    _evaluations[result["id"]] = result
    return EvaluationOut.model_validate(result)


@app.get("/api/evaluation/{evaluation_id}", response_model=EvaluationOut)
def get_evaluation(evaluation_id: str) -> EvaluationOut:
    result = _evaluations.get(evaluation_id)
    if result is None:
        raise HTTPException(404, "Unknown evaluation id (results are kept in memory only).")
    return EvaluationOut.model_validate(result)


@app.get("/api/validation")
def validation() -> dict:
    return {"metrics": _validation_metrics() or []}


def _validation_metrics() -> list | None:
    """Report cached baseline-vs-deep-model agreement with human marks.

    Metrics are produced by `training/evaluate.py` on the human-graded set and
    written to `training/results/validation.json`. Nothing is fabricated here:
    if the file is absent the API returns null and the UI hides the table.
    """
    path = Path(__file__).resolve().parent.parent / "training" / "results" / "validation.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
