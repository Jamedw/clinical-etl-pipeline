"""Tests for the Hugging Face NER baseline extractor.

The actual `transformers` pipeline is mocked out entirely (via the
`lru_cache`-wrapped `_get_pipeline`) so these tests run fast and offline,
without downloading the biomedical NER model.
"""

from __future__ import annotations

from clinical_etl.extract import baseline_ner
from clinical_etl.schemas import EntityType


def _fake_raw_entity(entity_group: str, word: str, start: int, end: int, score: float = 0.95) -> dict:
    return {"entity_group": entity_group, "score": score, "word": word, "start": start, "end": end}


class FakePipeline:
    """Stands in for the `transformers.pipeline("ner", ...)` callable."""

    def __init__(self, outputs_by_chunk: dict[str, list[dict]]):
        self._outputs_by_chunk = outputs_by_chunk

    def __call__(self, chunk: str) -> list[dict]:
        return self._outputs_by_chunk.get(chunk, [])


def test_extract_entities_maps_known_labels(monkeypatch):
    text = "Patient has Allergic rhinitis and takes Claritin daily."
    dx_start = text.index("Allergic rhinitis")
    med_start = text.index("Claritin")
    fake = FakePipeline(
        {
            text: [
                _fake_raw_entity(
                    "Disease_disorder", "Allergic rhinitis", dx_start, dx_start + len("Allergic rhinitis")
                ),
                _fake_raw_entity("Medication", "Claritin", med_start, med_start + len("Claritin")),
            ]
        }
    )
    monkeypatch.setattr(baseline_ner, "_get_pipeline", lambda: fake)

    entities = baseline_ner.extract_entities(text)

    labels = {(e.text, e.label) for e in entities}
    assert ("Allergic rhinitis", EntityType.DIAGNOSIS) in labels
    assert ("Claritin", EntityType.MEDICATION) in labels


def test_extract_entities_drops_unmapped_labels(monkeypatch):
    text = "Patient is 45 years old."
    fake = FakePipeline({text: [_fake_raw_entity("Age", "45 years old", 12, 24)]})
    monkeypatch.setattr(baseline_ner, "_get_pipeline", lambda: fake)

    entities = baseline_ner.extract_entities(text)

    assert entities == []


def test_extract_entities_drops_short_surface_text(monkeypatch):
    text = "He was prescribed X for it."
    fake = FakePipeline({text: [_fake_raw_entity("Medication", "X", 19, 20)]})
    monkeypatch.setattr(baseline_ner, "_get_pipeline", lambda: fake)

    entities = baseline_ner.extract_entities(text)

    assert entities == []


def test_extract_entities_dedupes_keeping_highest_score(monkeypatch):
    text = "Claritin helps. Claritin is well tolerated."
    fake = FakePipeline(
        {
            text: [
                _fake_raw_entity("Medication", "Claritin", 0, 8, score=0.80),
                _fake_raw_entity("Medication", "Claritin", 16, 24, score=0.99),
            ]
        }
    )
    monkeypatch.setattr(baseline_ner, "_get_pipeline", lambda: fake)

    entities = baseline_ner.extract_entities(text)

    matches = [e for e in entities if e.text.lower() == "claritin"]
    assert len(matches) == 1
    assert matches[0].score == 0.99


def test_merge_adjacent_wordpieces_joins_contiguous_same_label_spans():
    chunk = "She takes Claritin daily."
    start = chunk.index("Claritin")
    end = start + len("Claritin")
    raw = [
        _fake_raw_entity("Medication", "cl", start, start + 2),
        _fake_raw_entity("Medication", "##aritin", start + 2, end),
    ]

    merged = baseline_ner._merge_adjacent_wordpieces(raw, chunk)

    assert len(merged) == 1
    assert merged[0]["word"] == "Claritin"
    assert merged[0]["start"] == start
    assert merged[0]["end"] == end


def test_merge_adjacent_wordpieces_does_not_merge_different_labels():
    chunk = "Claritin helps rhinitis."
    raw = [
        _fake_raw_entity("Medication", "Claritin", 0, 8),
        _fake_raw_entity("Disease_disorder", "rhinitis", 15, 23),
    ]

    merged = baseline_ner._merge_adjacent_wordpieces(raw, chunk)

    assert len(merged) == 2


def test_merge_adjacent_wordpieces_does_not_merge_across_a_gap():
    chunk = "Claritin and Zyrtec both help."
    raw = [
        _fake_raw_entity("Medication", "Claritin", 0, 8),
        _fake_raw_entity("Medication", "Zyrtec", 13, 19),
    ]

    merged = baseline_ner._merge_adjacent_wordpieces(raw, chunk)

    assert len(merged) == 2


def test_merge_adjacent_wordpieces_empty_input():
    assert baseline_ner._merge_adjacent_wordpieces([], "") == []
