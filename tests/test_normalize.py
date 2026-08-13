from clinical_etl.normalize import normalize_all, normalize_entity
from clinical_etl.schemas import EntityType


def test_normalize_entity_exact_match():
    result = normalize_entity("hypertension", EntityType.DIAGNOSIS)
    assert result.canonical_name == "Essential hypertension"
    assert result.code == "I10"
    assert result.code_system == "ICD-10-CM (demo subset)"


def test_normalize_entity_alias_match():
    result = normalize_entity("HTN", EntityType.DIAGNOSIS)
    assert result.canonical_name == "Essential hypertension"


def test_normalize_entity_drug_alias():
    result = normalize_entity("zyrtec", EntityType.MEDICATION)
    assert result.canonical_name == "Cetirizine"
    assert result.code_system == "RxNorm (demo subset)"


def test_normalize_entity_no_match_returns_unresolved():
    result = normalize_entity("completely made up nonsense condition xyz", EntityType.DIAGNOSIS)
    assert result.canonical_name is None
    assert result.code is None


def test_normalize_entity_unsupported_type_passes_through():
    result = normalize_entity("appendectomy", EntityType.PROCEDURE)
    assert result.canonical_name is None
    assert result.entity_type == EntityType.PROCEDURE


def test_normalize_all_combines_fields():
    results = normalize_all(
        diagnoses=["hypertension"], medications=["zyrtec"], procedures=["appendectomy"]
    )
    assert len(results) == 3
    types = {r.entity_type for r in results}
    assert types == {EntityType.DIAGNOSIS, EntityType.MEDICATION, EntityType.PROCEDURE}
