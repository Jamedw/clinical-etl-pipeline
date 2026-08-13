"""Ingest the MTSamples medical-transcription dataset.

MTSamples (~5,000 de-identified, publicly available medical transcription
samples, CC0 license, originally scraped from mtsamples.com) is loaded via
the Hugging Face `datasets` library rather than a bundled CSV, so no PHI or
license-restricted data ever lives in this repo.

Source: https://huggingface.co/datasets/tchebonenko/MedicalTranscriptions
(mirrors the Kaggle "Medical Transcriptions" dataset, CC0: Public Domain).
"""

from __future__ import annotations

import json
import re

from clinical_etl.config import DATA_DIR
from clinical_etl.schemas import RawNote

HF_DATASET_NAME = "tchebonenko/MedicalTranscriptions"
CACHE_PATH = DATA_DIR / "mtsamples.jsonl"

_WHITESPACE_RE = re.compile(r"[ \t]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")


def _clean_text(value: str | None) -> str | None:
    if value is None:
        return None
    text = value.strip()
    text = _WHITESPACE_RE.sub(" ", text)
    text = _BLANK_LINES_RE.sub("\n\n", text)
    return text or None


def load_raw_notes(limit: int | None = None, use_cache: bool = True) -> list[RawNote]:
    """Load, clean, and dedupe MTSamples notes.

    Downloads via `datasets` on first use and caches to a local JSONL file
    (gitignored) so repeated runs/tests don't re-hit the Hugging Face Hub.
    """
    if use_cache and CACHE_PATH.exists():
        notes = _load_from_cache()
    else:
        notes = _load_from_hub()
        _write_cache(notes)

    if limit is not None:
        notes = notes[:limit]
    return notes


def _load_from_hub() -> list[RawNote]:
    from datasets import load_dataset

    ds = load_dataset(HF_DATASET_NAME, split="train")

    seen_transcriptions: set[str] = set()
    notes: list[RawNote] = []
    for idx, row in enumerate(ds):
        transcription = _clean_text(row.get("transcription"))
        if not transcription:
            continue
        # MTSamples has some exact-duplicate transcripts; keep the first.
        dedupe_key = transcription[:500]
        if dedupe_key in seen_transcriptions:
            continue
        seen_transcriptions.add(dedupe_key)

        notes.append(
            RawNote(
                note_id=f"mtsamples-{idx}",
                specialty=_clean_text(row.get("medical_specialty")),
                sample_name=_clean_text(row.get("sample_name")),
                description=_clean_text(row.get("description")),
                transcription=transcription,
                keywords=_clean_text(row.get("keywords")),
            )
        )
    return notes


def _write_cache(notes: list[RawNote]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with CACHE_PATH.open("w", encoding="utf-8") as f:
        for note in notes:
            f.write(note.model_dump_json() + "\n")


def _load_from_cache() -> list[RawNote]:
    notes = []
    with CACHE_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                notes.append(RawNote.model_validate(json.loads(line)))
    return notes


def specialty_counts(notes: list[RawNote]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for note in notes:
        key = note.specialty or "Unknown"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


if __name__ == "__main__":
    all_notes = load_raw_notes(use_cache=False)
    print(f"Loaded {len(all_notes)} cleaned, deduped notes -> {CACHE_PATH}")
    for specialty, count in list(specialty_counts(all_notes).items())[:10]:
        print(f"  {specialty:35s} {count}")
