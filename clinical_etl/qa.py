"""QA layer: schema validation, hallucination (grounding) checks, and
cross-extractor agreement scoring.

Three independent signals feed a composite confidence score for each record:

1. **Schema validity** — the LLM output already passed Pydantic validation
   just by being constructed as a `StructuredExtraction`; here we additionally
   flag the degenerate case where an LLM returns literally nothing from a
   substantial note (a common LLM-extraction failure mode).
2. **Grounding / hallucination check** — every LLM-extracted field is fuzzy-
   matched back against the source note text. A field that isn't findable in
   the source is flagged as a potential hallucination.
3. **Cross-extractor agreement** — the independently-computed HF NER baseline
   and the LLM extraction are compared; low overlap is a signal to route a
   record for human review, exactly the kind of "internal tool for iterative
   model improvement" the JD asks for.
"""

from __future__ import annotations

from rapidfuzz import fuzz

from clinical_etl.config import GROUNDING_MATCH_THRESHOLD
from clinical_etl.schemas import EntityType, ExtractedEntity, QAResult, StructuredExtraction

_MIN_NOTE_LENGTH_FOR_NONEMPTY_CHECK = 200


def _is_grounded(field_value: str, source_text: str) -> bool:
    score = fuzz.partial_ratio(field_value.lower(), source_text.lower())
    return score >= GROUNDING_MATCH_THRESHOLD


def check_hallucinations(extraction: StructuredExtraction, source_text: str) -> list[str]:
    flags: list[str] = []

    def check_list(field_name: str, values: list[str]) -> None:
        for value in values:
            if value and not _is_grounded(value, source_text):
                flags.append(f"{field_name}: '{value}'")

    check_list("diagnoses", extraction.diagnoses)
    check_list("medications", extraction.medications)
    check_list("procedures", extraction.procedures)

    for field_name, value in (
        ("chief_complaint", extraction.chief_complaint),
        ("follow_up_plan", extraction.follow_up_plan),
    ):
        if value and not _is_grounded(value, source_text):
            flags.append(f"{field_name}: '{value}'")

    return flags


def check_schema_valid(extraction: StructuredExtraction, source_text: str) -> bool:
    """Flag the degenerate "extracted nothing from a substantial note" case."""
    is_fully_empty = not any(
        [
            extraction.diagnoses,
            extraction.medications,
            extraction.procedures,
            extraction.chief_complaint,
            extraction.follow_up_plan,
        ]
    )
    if is_fully_empty and len(source_text) > _MIN_NOTE_LENGTH_FOR_NONEMPTY_CHECK:
        return False
    return True


def _entity_texts(entities: list[ExtractedEntity], label: EntityType) -> set[str]:
    return {e.text.lower().strip() for e in entities if e.label == label}


def _fuzzy_set_overlap(set_a: set[str], set_b: set[str], threshold: int = 80) -> tuple[int, int]:
    """Return (matched_pairs, union_size) using fuzzy containment matching."""
    if not set_a and not set_b:
        return (0, 0)
    matches = 0
    for a in set_a:
        best = max((fuzz.token_set_ratio(a, b) for b in set_b), default=0)
        if best >= threshold:
            matches += 1
            # Approximate: don't double count b's, good enough for a QA signal.
    union_size = len(set_a | set_b) or 1
    return (matches, union_size)


def compute_agreement(
    baseline_entities: list[ExtractedEntity], extraction: StructuredExtraction
) -> float:
    """Fuzzy-overlap agreement (0-1) between the HF baseline and LLM extraction."""
    pairs = [
        (EntityType.DIAGNOSIS, set(d.lower().strip() for d in extraction.diagnoses)),
        (EntityType.MEDICATION, set(m.lower().strip() for m in extraction.medications)),
    ]

    total_matches = 0
    total_union = 0
    for label, llm_set in pairs:
        baseline_set = _entity_texts(baseline_entities, label)
        matches, union_size = _fuzzy_set_overlap(baseline_set, llm_set)
        total_matches += matches
        total_union += union_size

    if total_union == 0:
        return 1.0  # nothing extracted by either side on this field set — trivially agree
    return round(total_matches / total_union, 4)


def run_qa(
    extraction: StructuredExtraction,
    baseline_entities: list[ExtractedEntity],
    source_text: str,
) -> QAResult:
    schema_valid = check_schema_valid(extraction, source_text)
    hallucination_flags = check_hallucinations(extraction, source_text)
    agreement_score = compute_agreement(baseline_entities, extraction)

    total_fields = (
        len(extraction.diagnoses)
        + len(extraction.medications)
        + len(extraction.procedures)
        + (1 if extraction.chief_complaint else 0)
        + (1 if extraction.follow_up_plan else 0)
    )
    grounding_rate = 1.0 - (len(hallucination_flags) / total_fields if total_fields else 0.0)

    confidence = round(
        0.5 * (1.0 if schema_valid else 0.0) + 0.3 * grounding_rate + 0.2 * agreement_score,
        4,
    )

    notes = []
    if not schema_valid:
        notes.append("Extraction returned empty on a substantial note.")
    if hallucination_flags:
        notes.append(f"{len(hallucination_flags)} field(s) could not be grounded in source text.")
    if agreement_score < 0.3 and total_fields > 0:
        notes.append("Low agreement between baseline NER and LLM extraction — flag for review.")

    return QAResult(
        schema_valid=schema_valid,
        hallucination_flags=hallucination_flags,
        agreement_score=agreement_score,
        confidence=confidence,
        notes=notes,
    )
