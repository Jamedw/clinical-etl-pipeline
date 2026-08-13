"""FastAPI service exposing the extraction pipeline on-demand and run metrics.

Mirrors the conventions already used in `rag-app`'s `main.py`: explicit
Pydantic request/response schemas, 503 when the LLM API key isn't
configured, 502 for upstream LLM errors, 404 for missing runs.
"""

from __future__ import annotations

import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from clinical_etl.config import CORS_ORIGINS, GOOGLE_API_KEY
from clinical_etl.extract.baseline_ner import extract_entities
from clinical_etl.extract.llm_extractor import extract_structured
from clinical_etl.normalize import normalize_all
from clinical_etl.observability.metrics import compute_run_metrics
from clinical_etl.pipeline import load_run_results
from clinical_etl.qa import run_qa
from clinical_etl.schemas import (
    ExtractRequest,
    ExtractResponse,
    HealthResponse,
    PipelineRecordResult,
    QAResult,
    RunMetricsResponse,
)

app = FastAPI(title="Clinical Text ETL API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", llm_configured=bool(GOOGLE_API_KEY))


@app.post("/api/extract", response_model=ExtractResponse)
def extract(request: ExtractRequest):
    start = time.perf_counter()
    baseline_entities = extract_entities(request.text)

    if not GOOGLE_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="GOOGLE_API_KEY is not configured. Set it in .env to enable "
            "LLM-based extraction (the baseline NER extractor requires no key).",
        )

    try:
        llm_extraction = extract_structured(request.text)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"LLM extraction error: {exc}") from exc

    normalized = normalize_all(
        llm_extraction.diagnoses, llm_extraction.medications, llm_extraction.procedures
    )
    qa_result: QAResult = run_qa(llm_extraction, baseline_entities, request.text)
    latency_ms = (time.perf_counter() - start) * 1000

    result = PipelineRecordResult(
        note_id="ad-hoc",
        baseline_entities=baseline_entities,
        llm_extraction=llm_extraction,
        normalized_entities=normalized,
        qa=qa_result,
        latency_ms=latency_ms,
        status="ok",
    )
    return ExtractResponse(result=result)


@app.get("/api/runs/{run_id}/metrics", response_model=RunMetricsResponse)
def run_metrics(run_id: str):
    results = load_run_results(run_id)
    if not results:
        raise HTTPException(status_code=404, detail=f"No results found for run_id={run_id}")
    return compute_run_metrics(run_id, results)
