import asyncio

import pytest

from clinical_etl import pipeline
from clinical_etl.schemas import EntityType, ExtractedEntity, StructuredExtraction


@pytest.fixture(autouse=True)
def _use_temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "CLINICAL_ETL_DB", str(tmp_path / "test_pipeline.db"))


@pytest.fixture
def mock_extractors(monkeypatch):
    def fake_extract_entities(text):
        return [ExtractedEntity(text="Zyrtec", label=EntityType.MEDICATION, source="baseline")]

    def fake_extract_structured(text):
        return StructuredExtraction(
            diagnoses=["Allergic rhinitis"], medications=["Zyrtec"], procedures=[]
        )

    monkeypatch.setattr(pipeline, "extract_entities", fake_extract_entities)
    monkeypatch.setattr(pipeline, "extract_structured", fake_extract_structured)


def test_process_note_success(sample_note, mock_extractors):
    result = pipeline.process_note(sample_note)
    assert result.status == "ok"
    assert result.note_id == sample_note.note_id
    assert result.llm_extraction.diagnoses == ["Allergic rhinitis"]
    assert len(result.normalized_entities) == 2  # 1 diagnosis + 1 medication
    assert result.latency_ms >= 0


def test_process_note_handles_extractor_error(sample_note, monkeypatch):
    def raise_error(text):
        raise RuntimeError("boom")

    monkeypatch.setattr(pipeline, "extract_entities", raise_error)
    result = pipeline.process_note(sample_note)
    assert result.status == "error"
    assert result.error is not None
    assert "boom" in result.qa.notes[0]


def test_run_batch_and_load_results(sample_note, mock_extractors):
    run_id = asyncio.run(pipeline.run_batch([sample_note], run_id="test-run"))
    assert run_id == "test-run"

    results = pipeline.load_run_results("test-run")
    assert len(results) == 1
    assert results[0].note_id == sample_note.note_id


def test_run_batch_resumes_without_reprocessing(sample_note, mock_extractors, monkeypatch):
    calls = {"count": 0}
    original = pipeline.process_note

    def counting_process_note(note):
        calls["count"] += 1
        return original(note)

    monkeypatch.setattr(pipeline, "process_note", counting_process_note)

    asyncio.run(pipeline.run_batch([sample_note], run_id="resume-run"))
    assert calls["count"] == 1

    # Re-running with the same run_id should skip the already-processed note.
    asyncio.run(pipeline.run_batch([sample_note], run_id="resume-run"))
    assert calls["count"] == 1
