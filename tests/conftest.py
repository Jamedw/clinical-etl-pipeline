import pytest

from clinical_etl.schemas import EntityType, ExtractedEntity, RawNote, StructuredExtraction

SAMPLE_TEXT = (
    "SUBJECTIVE: This 23-year-old white female presents with complaint of allergies. "
    "She has tried Claritin and Zyrtec. MEDICATIONS: Ortho Tri-Cyclen. "
    "ASSESSMENT: Allergic rhinitis. PLAN: Nasonex two sprays in each nostril."
)


@pytest.fixture
def sample_note() -> RawNote:
    return RawNote(
        note_id="test-1",
        specialty="Allergy / Immunology",
        sample_name="Allergic Rhinitis",
        description="Test note",
        transcription=SAMPLE_TEXT,
        keywords="allergy, rhinitis",
    )


@pytest.fixture
def sample_extraction() -> StructuredExtraction:
    return StructuredExtraction(
        specialty_guess="Allergy / Immunology",
        chief_complaint="Complaint of allergies",
        diagnoses=["Allergic rhinitis"],
        medications=["Claritin", "Zyrtec", "Ortho Tri-Cyclen", "Nasonex"],
        procedures=[],
        follow_up_plan="Nasonex two sprays in each nostril",
    )


@pytest.fixture
def sample_baseline_entities() -> list[ExtractedEntity]:
    return [
        ExtractedEntity(text="Claritin", label=EntityType.MEDICATION, score=0.99, source="baseline"),
        ExtractedEntity(text="Zyrtec", label=EntityType.MEDICATION, score=0.97, source="baseline"),
        ExtractedEntity(text="Allergic", label=EntityType.SYMPTOM, score=0.98, source="baseline"),
    ]
