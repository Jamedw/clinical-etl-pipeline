"""Pydantic schemas shared across ingestion, extraction, QA, and the API."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class EntityType(str, Enum):
    DIAGNOSIS = "DIAGNOSIS"
    MEDICATION = "MEDICATION"
    PROCEDURE = "PROCEDURE"
    SYMPTOM = "SYMPTOM"
    OTHER = "OTHER"


class RawNote(BaseModel):
    """A single MTSamples record after ingestion/cleaning."""

    note_id: str
    specialty: str | None = None
    sample_name: str | None = None
    description: str | None = None
    transcription: str
    keywords: str | None = None


class ExtractedEntity(BaseModel):
    """A single entity span produced by either extractor."""

    text: str
    label: EntityType
    score: float | None = Field(default=None, description="Model confidence, 0-1")
    source: str = Field(description="'baseline' (HF NER) or 'llm' (Gemini)")


class StructuredExtraction(BaseModel):
    """Target structured record — what both extractors are trying to produce.

    This is the schema handed to Gemini as a structured-output target, and is
    also the schema used for the hand-labeled eval gold set.
    """

    specialty_guess: str | None = Field(
        default=None, description="Best-guess medical specialty for this note"
    )
    chief_complaint: str | None = Field(
        default=None, description="Primary reason for the visit/procedure, if stated"
    )
    diagnoses: list[str] = Field(default_factory=list)
    medications: list[str] = Field(default_factory=list)
    procedures: list[str] = Field(default_factory=list)
    follow_up_plan: str | None = Field(
        default=None, description="Follow-up / discharge plan, if stated"
    )


class NormalizedEntity(BaseModel):
    """An extracted entity resolved against a local reference table."""

    raw_text: str
    entity_type: EntityType
    canonical_name: str | None = None
    code: str | None = None
    code_system: str | None = None
    match_score: float | None = Field(default=None, description="rapidfuzz score, 0-100")


class QAResult(BaseModel):
    """Validation / quality signals computed for one record."""

    schema_valid: bool = True
    hallucination_flags: list[str] = Field(
        default_factory=list,
        description="LLM-extracted fields that could not be grounded in the source text",
    )
    agreement_score: float = Field(
        default=0.0, description="Overlap (0-1) between baseline NER and LLM entity sets"
    )
    confidence: float = Field(
        default=0.0, description="Composite 0-1 confidence for this record's extraction"
    )
    notes: list[str] = Field(default_factory=list)


class PipelineRecordResult(BaseModel):
    """Full output for a single note after running through the pipeline."""

    note_id: str
    specialty: str | None = None
    baseline_entities: list[ExtractedEntity] = Field(default_factory=list)
    llm_extraction: StructuredExtraction | None = None
    normalized_entities: list[NormalizedEntity] = Field(default_factory=list)
    qa: QAResult = Field(default_factory=QAResult)
    latency_ms: float = 0.0
    status: str = "ok"
    error: str | None = None


class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=1)


class ExtractResponse(BaseModel):
    result: PipelineRecordResult


class RunMetricsResponse(BaseModel):
    run_id: str
    record_count: int
    success_rate: float
    mean_confidence: float
    mean_agreement: float
    hallucination_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    specialty_distribution: dict[str, int]


class HealthResponse(BaseModel):
    status: str
    llm_configured: bool
