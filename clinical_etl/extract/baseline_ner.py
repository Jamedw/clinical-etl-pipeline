"""Traditional-NLP baseline extractor: Hugging Face biomedical NER.

Uses `d4data/biomedical-ner-all` (DistilBERT fine-tuned on MACCROBAT, 107
biomedical entity types) via `transformers.pipeline`. Long notes are
chunked with spaCy first (see `preprocess.py`) since the model has a
512-token limit.

This is the "modern NLP framework" half of the hybrid pipeline — it runs
without any API key or network call at inference time (only the one-time
model download), so it's also what CI and offline demos fall back to.
"""

from __future__ import annotations

from functools import lru_cache

from clinical_etl.preprocess import chunk_text
from clinical_etl.schemas import EntityType, ExtractedEntity

# Map the model's fine-grained MACCROBAT labels onto the coarse entity types
# this project cares about. Labels not listed here (Age, Date, Color, Lab_value,
# etc.) are dropped — they're not part of the structured schema we're comparing
# against the LLM extraction or the eval gold set.
_LABEL_MAP: dict[str, EntityType] = {
    "Disease_disorder": EntityType.DIAGNOSIS,
    "Sign_symptom": EntityType.SYMPTOM,
    "Medication": EntityType.MEDICATION,
    "Diagnostic_procedure": EntityType.PROCEDURE,
    "Therapeutic_procedure": EntityType.PROCEDURE,
}


@lru_cache(maxsize=1)
def _get_pipeline():
    from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

    from clinical_etl.config import HF_NER_MODEL

    tokenizer = AutoTokenizer.from_pretrained(HF_NER_MODEL)
    model = AutoModelForTokenClassification.from_pretrained(HF_NER_MODEL)
    return pipeline(
        "ner",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
    )


def _merge_adjacent_wordpieces(raw_entities: list[dict], chunk: str) -> list[dict]:
    """Work around a real quirk of this model/tokenizer combination.

    With `aggregation_strategy="simple"`, HF only merges consecutive tokens
    that share a contiguous B-/I- tag sequence. For several common drug names
    (e.g. "Claritin" -> "cl" + "##aritin", "Nasonex" -> "nas" + "##one") this
    model predicts back-to-back B- tags instead of B-/I-, so the pipeline
    emits two adjacent same-label entities instead of one. Since this is a
    real, observed failure mode (not a hypothetical), we do a second
    offset-based merge pass: adjacent same-label spans with no gap (or only a
    "##" wordpiece boundary) are merged, and the surface text is re-sliced
    from the original chunk (not reconstructed from `word` tokens) to avoid
    "##" artifacts and preserve original casing/spacing.
    """
    if not raw_entities:
        return []

    sorted_entities = sorted(raw_entities, key=lambda e: e["start"])
    merged: list[dict] = [dict(sorted_entities[0])]

    for ent in sorted_entities[1:]:
        prev = merged[-1]
        gap = chunk[prev["end"] : ent["start"]]
        if ent["entity_group"] == prev["entity_group"] and gap.strip() == "":
            prev["end"] = ent["end"]
            prev["score"] = max(prev["score"], ent["score"])
        else:
            merged.append(dict(ent))

    for ent in merged:
        ent["word"] = chunk[ent["start"] : ent["end"]]

    return merged


def extract_entities(text: str) -> list[ExtractedEntity]:
    """Run the HF NER baseline over `text`, chunking long notes first."""
    ner_pipeline = _get_pipeline()
    chunks = chunk_text(text, max_chars=1200)

    seen: dict[tuple[str, EntityType], ExtractedEntity] = {}
    for chunk in chunks:
        if not chunk.strip():
            continue
        raw_entities = _merge_adjacent_wordpieces(ner_pipeline(chunk), chunk)
        for ent in raw_entities:
            label = _LABEL_MAP.get(ent["entity_group"])
            if label is None:
                continue
            surface = ent["word"].strip()
            if not surface or len(surface) < 2:
                continue
            key = (surface.lower(), label)
            score = float(ent["score"])
            existing = seen.get(key)
            if existing is None or (existing.score or 0) < score:
                seen[key] = ExtractedEntity(
                    text=surface, label=label, score=score, source="baseline"
                )

    return list(seen.values())
