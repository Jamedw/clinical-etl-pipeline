from clinical_etl.schemas import (
    EntityType,
    ExtractedEntity,
    PipelineRecordResult,
    QAResult,
    RawNote,
    StructuredExtraction,
)


def test_raw_note_requires_transcription():
    note = RawNote(note_id="n1", transcription="some text")
    assert note.transcription == "some text"
    assert note.specialty is None


def test_structured_extraction_defaults_to_empty_lists():
    extraction = StructuredExtraction()
    assert extraction.diagnoses == []
    assert extraction.medications == []
    assert extraction.procedures == []
    assert extraction.chief_complaint is None


def test_extracted_entity_label_is_enum():
    entity = ExtractedEntity(text="Zyrtec", label="MEDICATION", source="baseline")
    assert entity.label == EntityType.MEDICATION


def test_pipeline_record_result_defaults():
    result = PipelineRecordResult(note_id="n1")
    assert result.status == "ok"
    assert result.baseline_entities == []
    assert isinstance(result.qa, QAResult)
    assert result.qa.confidence == 0.0
