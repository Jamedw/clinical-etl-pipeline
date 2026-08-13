"""Entity resolution: fuzzy-match extracted free text to local reference tables.

Real ICD-10 / RxNorm terminology services require API access or licensing
beyond this project's scope, so `reference_data/diagnosis_codes.csv` and
`drug_aliases.csv` are small, hand-curated demo subsets (real, publicly
published ICD-10-CM codes and well-known RxNorm concept identifiers for
~30 common conditions/drugs each) that stand in for the concept of a
terminology service. They are illustrative, not a verified/complete mapping
— swapping in a real UMLS/RxNorm API call would be a drop-in replacement for
`_load_reference_table` + `_match`.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

from rapidfuzz import fuzz, process

from clinical_etl.config import (
    DIAGNOSIS_CODES_PATH,
    DRUG_ALIASES_PATH,
    NORMALIZATION_MATCH_THRESHOLD,
)
from clinical_etl.schemas import EntityType, NormalizedEntity


class ReferenceTable:
    def __init__(self, canonical_by_alias: dict[str, str], code_by_canonical: dict[str, str]):
        self.canonical_by_alias = canonical_by_alias
        self.code_by_canonical = code_by_canonical
        self.choices = list(canonical_by_alias.keys())


def _load_reference_table(path: Path, code_column: str) -> ReferenceTable:
    canonical_by_alias: dict[str, str] = {}
    code_by_canonical: dict[str, str] = {}

    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            canonical = row["canonical_name"].strip()
            code_by_canonical[canonical.lower()] = row[code_column].strip()
            canonical_by_alias[canonical.lower()] = canonical
            for alias in row["aliases"].split("|"):
                alias = alias.strip().lower()
                if alias:
                    canonical_by_alias[alias] = canonical

    return ReferenceTable(canonical_by_alias, code_by_canonical)


@lru_cache(maxsize=1)
def _diagnosis_table() -> ReferenceTable:
    return _load_reference_table(DIAGNOSIS_CODES_PATH, "icd10_code")


@lru_cache(maxsize=1)
def _drug_table() -> ReferenceTable:
    return _load_reference_table(DRUG_ALIASES_PATH, "rxnorm_code")


_TABLE_FOR_TYPE: dict[EntityType, tuple[str, str]] = {
    EntityType.DIAGNOSIS: ("diagnosis", "ICD-10-CM (demo subset)"),
    EntityType.MEDICATION: ("drug", "RxNorm (demo subset)"),
}


def _get_table(kind: str) -> ReferenceTable:
    return _diagnosis_table() if kind == "diagnosis" else _drug_table()


def normalize_entity(raw_text: str, entity_type: EntityType) -> NormalizedEntity:
    """Fuzzy-match a single extracted entity against the relevant reference table.

    Falls back to an unresolved `NormalizedEntity` (canonical_name/code = None)
    if there's no reference table for this entity type, or no match clears
    `NORMALIZATION_MATCH_THRESHOLD`.
    """
    table_info = _TABLE_FOR_TYPE.get(entity_type)
    if table_info is None:
        return NormalizedEntity(raw_text=raw_text, entity_type=entity_type)

    kind, code_system = table_info
    table = _get_table(kind)

    match = process.extractOne(
        raw_text.lower(), table.choices, scorer=fuzz.WRatio
    )
    if match is None or match[1] < NORMALIZATION_MATCH_THRESHOLD:
        return NormalizedEntity(raw_text=raw_text, entity_type=entity_type)

    matched_alias, score, _ = match
    canonical = table.canonical_by_alias[matched_alias]
    code = table.code_by_canonical[canonical.lower()]

    return NormalizedEntity(
        raw_text=raw_text,
        entity_type=entity_type,
        canonical_name=canonical,
        code=code,
        code_system=code_system,
        match_score=float(score),
    )


def normalize_all(
    diagnoses: list[str], medications: list[str], procedures: list[str] | None = None
) -> list[NormalizedEntity]:
    """Normalize every field of a `StructuredExtraction` into one flat list."""
    results: list[NormalizedEntity] = []
    for text in diagnoses:
        results.append(normalize_entity(text, EntityType.DIAGNOSIS))
    for text in medications:
        results.append(normalize_entity(text, EntityType.MEDICATION))
    for text in procedures or []:
        results.append(normalize_entity(text, EntityType.PROCEDURE))
    return results
