"""Stages 6-8 — concept-level evaluation, mark calculation, feedback.

Marks are derived from *learned semantic representations*, not keyword presence:
each expected concept is compared against every sentence of the student's answer
with the selected deep model (Sentence-BERT or the Siamese BiLSTM), and the best
matching sentence provides the concept's coverage score. Partial credit is
awarded on a soft ramp between a partial and a full threshold.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Protocol, Sequence

PARTIAL_T = 0.38   # below this the concept is considered missing
FULL_T = 0.62      # at/above this the concept is fully credited


class SemanticModel(Protocol):
    def similarity(self, a: str, b: str) -> float: ...
    def similarity_matrix(self, left: List[str], right: List[str]): ...


@dataclass
class ConceptSpec:
    name: str
    weight: float = 1.0


@dataclass
class ConceptScore:
    concept: str
    weight: float
    similarity: float
    covered: bool
    evidence: str


@dataclass
class QuestionScore:
    number: str
    max_marks: float
    awarded_marks: float
    semantic_similarity: float
    baseline_similarity: float
    concept_coverage: float
    completeness: float
    relevance: float
    concepts: List[ConceptScore] = field(default_factory=list)
    feedback: str = ""


def split_sentences(text: str) -> List[str]:
    parts = [p.strip() for p in re.split(r"(?<=[.!?;])\s+|\n+", text) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _credit(sim: float) -> float:
    if sim >= FULL_T:
        return 1.0
    if sim <= PARTIAL_T:
        return 0.0
    return (sim - PARTIAL_T) / (FULL_T - PARTIAL_T)


def score_question(
    number: str,
    student_answer: str,
    reference_answer: str,
    concepts: Sequence[ConceptSpec],
    max_marks: float,
    semantic: SemanticModel,
    baseline_similarity: float,
) -> QuestionScore:
    sentences = split_sentences(student_answer)
    concept_names = [c.name for c in concepts if c.name.strip()]

    if not student_answer.strip() or not concept_names:
        return QuestionScore(
            number=number,
            max_marks=max_marks,
            awarded_marks=0.0,
            semantic_similarity=0.0,
            baseline_similarity=baseline_similarity,
            concept_coverage=0.0,
            completeness=0.0,
            relevance=0.0,
            concepts=[ConceptScore(c.name, c.weight, 0.0, False, "") for c in concepts],
            feedback="No readable answer was extracted for this question.",
        )

    matrix = semantic.similarity_matrix(concept_names, sentences)
    scores: List[ConceptScore] = []
    for row, spec in zip(matrix, [c for c in concepts if c.name.strip()]):
        best = int(row.argmax())
        sim = float(row[best])
        scores.append(
            ConceptScore(
                concept=spec.name,
                weight=spec.weight,
                similarity=sim,
                covered=sim >= FULL_T,
                evidence=sentences[best],
            )
        )

    total_weight = sum(s.weight for s in scores) or 1.0
    weighted_credit = sum(_credit(s.similarity) * s.weight for s in scores) / total_weight

    whole_sim = semantic.similarity(student_answer, reference_answer or " ".join(concept_names))
    coverage = sum(1 for s in scores if s.covered) / len(scores)
    completeness = _length_completeness(student_answer, reference_answer)
    relevance = whole_sim

    # Marks: concept-weighted credit dominates, tempered by global semantic
    # similarity and completeness of the exposition.
    marks = max_marks * (0.7 * weighted_credit + 0.2 * whole_sim + 0.1 * completeness)
    marks = round(min(marks, max_marks) * 10) / 10

    return QuestionScore(
        number=number,
        max_marks=max_marks,
        awarded_marks=marks,
        semantic_similarity=whole_sim,
        baseline_similarity=baseline_similarity,
        concept_coverage=coverage,
        completeness=completeness,
        relevance=relevance,
        concepts=scores,
        feedback=build_feedback(scores, whole_sim, completeness),
    )


def _length_completeness(student: str, reference: str) -> float:
    s = len(student.split())
    r = len(reference.split()) if reference.strip() else max(s, 1)
    if r == 0:
        return 0.0
    return float(min(s / max(r * 0.75, 1), 1.0))


def build_feedback(scores: Sequence[ConceptScore], similarity: float, completeness: float) -> str:
    covered = [s.concept for s in scores if s.covered]
    partial = [s.concept for s in scores if not s.covered and s.similarity > PARTIAL_T]
    missing = [s.concept for s in scores if s.similarity <= PARTIAL_T]

    bits: List[str] = []
    if covered:
        bits.append("The answer clearly explains " + _join(covered) + ".")
    if partial:
        bits.append(_join(partial).capitalize() + " is only partially developed.")
    if missing:
        bits.append("Missing or unclear: " + _join(missing) + ".")
    if similarity < 0.4:
        bits.append("Overall the response drifts from the expected reference answer.")
    if completeness < 0.5:
        bits.append("The response is noticeably shorter than the expected depth.")
    if not bits:
        bits.append("The answer matches the reference well.")
    return " ".join(bits)


def _join(items: Sequence[str]) -> str:
    items = list(items)
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]
