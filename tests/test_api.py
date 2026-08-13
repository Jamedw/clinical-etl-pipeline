from fastapi.testclient import TestClient

from api import main as api_main
from clinical_etl.schemas import EntityType, ExtractedEntity, StructuredExtraction

client = TestClient(api_main.app)


def test_health_reports_llm_configured_flag(monkeypatch):
    monkeypatch.setattr(api_main, "GOOGLE_API_KEY", "fake-key")
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "llm_configured": True}


def test_extract_without_api_key_returns_503(monkeypatch):
    monkeypatch.setattr(api_main, "GOOGLE_API_KEY", "")
    monkeypatch.setattr(api_main, "extract_entities", lambda text: [])
    resp = client.post("/api/extract", json={"text": "some note text"})
    assert resp.status_code == 503


def test_extract_success(monkeypatch):
    monkeypatch.setattr(api_main, "GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(
        api_main,
        "extract_entities",
        lambda text: [ExtractedEntity(text="Zyrtec", label=EntityType.MEDICATION, source="baseline")],
    )
    monkeypatch.setattr(
        api_main,
        "extract_structured",
        lambda text: StructuredExtraction(diagnoses=["Allergic rhinitis"], medications=["Zyrtec"]),
    )

    resp = client.post("/api/extract", json={"text": "some note text"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["result"]["llm_extraction"]["diagnoses"] == ["Allergic rhinitis"]
    assert body["result"]["status"] == "ok"


def test_extract_llm_error_returns_502(monkeypatch):
    monkeypatch.setattr(api_main, "GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(api_main, "extract_entities", lambda text: [])

    def raise_error(text):
        raise RuntimeError("upstream failure")

    monkeypatch.setattr(api_main, "extract_structured", raise_error)
    resp = client.post("/api/extract", json={"text": "some note text"})
    assert resp.status_code == 502


def test_extract_rejects_empty_text():
    resp = client.post("/api/extract", json={"text": ""})
    assert resp.status_code == 422


def test_run_metrics_404_for_unknown_run(monkeypatch, tmp_path):
    monkeypatch.setattr(api_main, "load_run_results", lambda run_id: [])
    resp = client.get("/api/runs/nonexistent/metrics")
    assert resp.status_code == 404
