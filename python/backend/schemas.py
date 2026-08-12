"""Pydantic request/response contracts for the DeepGrade API."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class ConceptIn(BaseModel):
    name: str
    weight: float = 1.0


class QuestionIn(BaseModel):
    number: str
    prompt: str = ""
    max_marks: float = Field(gt=0, le=100)
    reference_answer: str = ""
    concepts: List[ConceptIn] = []

    @field_validator("concepts")
    @classmethod
    def non_empty(cls, v: List[ConceptIn]) -> List[ConceptIn]:
        cleaned = [c for c in v if c.name.strip()]
        if not cleaned:
            raise ValueError("each question needs at least one expected concept")
        return cleaned


class SchemeIn(BaseModel):
    questions: List[QuestionIn]
    semantic_model: Literal["sentence_transformer", "siamese_bilstm"] = "sentence_transformer"
    transcript: str = ""

    @field_validator("questions")
    @classmethod
    def at_least_one(cls, v: List[QuestionIn]) -> List[QuestionIn]:
        if not v:
            raise ValueError("the marking scheme has no questions")
        return v


class ConceptOut(BaseModel):
    concept: str
    weight: float
    covered: bool
    similarity: float
    evidence: str


class QuestionOut(BaseModel):
    question_number: str
    prompt: str
    max_marks: float
    awarded_marks: float
    semantic_similarity: float
    baseline_similarity: float
    concept_coverage: float
    completeness: float
    relevance: float
    extracted_answer: str
    page: Optional[int]
    ocr_confidence: Optional[float]
    region_image: Optional[str]
    diagram_detected: bool
    diagram_components: List[str]
    concepts: List[ConceptOut]
    feedback: str


class ComparisonOut(BaseModel):
    model: str
    mae: float
    rmse: float
    pearson: float
    spearman: float


class EvaluationOut(BaseModel):
    id: str
    total_awarded: float
    total_max: float
    percentage: float
    ocr_model: str
    semantic_model: str
    sequence_model: str
    pages: int
    warnings: List[str]
    questions: List[QuestionOut]
    human_validation: Optional[List[ComparisonOut]] = None
