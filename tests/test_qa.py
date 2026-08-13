from clinical_etl.qa import check_hallucinations, check_schema_valid, compute_agreement, run_qa
from clinical_etl.schemas import EntityType, ExtractedEntity, StructuredExtraction
from tests.conftest import SAMPLE_TEXT


def test_check_hallucinations_flags_ungrounded_field():
    extraction = StructuredExtraction(diagnoses=["Made up diagnosis not in text at all"])
    flags = check_hallucinations(extraction, SAMPLE_TEXT)
    assert any("Made up diagnosis" in f for f in flags)


def test_check_hallucinations_passes_grounded_field(sample_extraction):
    flags = check_hallucinations(sample_extraction, SAMPLE_TEXT)
    assert flags == []


def test_check_schema_valid_flags_empty_extraction_on_substantial_note():
    empty = StructuredExtraction()
    assert check_schema_valid(empty, SAMPLE_TEXT) is False


def test_check_schema_valid_allows_empty_on_short_note():
    empty = StructuredExtraction()
    assert check_schema_valid(empty, "short note") is True


def test_compute_agreement_full_overlap():
    baseline = [
        ExtractedEntity(text="Zyrtec", label=EntityType.MEDICATION, source="baseline"),
    ]
    extraction = StructuredExtraction(medications=["Zyrtec"])
    score = compute_agreement(baseline, extraction)
    assert score == 1.0


def test_compute_agreement_no_overlap():
    baseline = [
        ExtractedEntity(text="Ibuprofen", label=EntityType.MEDICATION, source="baseline"),
    ]
    extraction = StructuredExtraction(medications=["Warfarin"])
    score = compute_agreement(baseline, extraction)
    assert score == 0.0


def test_run_qa_produces_composite_confidence(sample_extraction, sample_baseline_entities):
    qa = run_qa(sample_extraction, sample_baseline_entities, SAMPLE_TEXT)
    assert 0.0 <= qa.confidence <= 1.0
    assert qa.schema_valid is True
    assert qa.hallucination_flags == []
