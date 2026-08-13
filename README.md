# Clinical Text ETL Pipeline

A production-style ETL pipeline that turns unstructured clinical notes (free-text
transcriptions) into structured, validated, analysis-ready records — using a
**hybrid** of traditional NLP and LLM-based extraction, with a real evaluation
harness, batch inference infrastructure, and observability tooling on top.

Built as a self-contained demonstration of the stack described in Savant's
AI/ML Engineer job posting: LLM-based information extraction, entity
resolution/normalization, QA, large-scale batch inference, prompt evaluation,
and observability — applied to healthcare data (MTSamples).

[![CI](https://github.com/Jamedw/clinical-etl-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Jamedw/clinical-etl-pipeline/actions/workflows/ci.yml)

## Why hybrid?

The pipeline runs **two independent extractors** over every note and compares them:

1. **Baseline NLP** — [`d4data/biomedical-ner-all`](https://huggingface.co/d4data/biomedical-ner-all)
   (a DistilBERT model fine-tuned on MACCROBAT), run through a spaCy
   sentence-chunking preprocessor. Fast, free, no API key, but limited to a
   fixed label set and no contextual understanding (e.g. it can't tell a
   *ruled-out* diagnosis from a confirmed one).
2. **LLM structured extraction** — Google Gemini via LangChain's
   `with_structured_output`, bound directly to a Pydantic schema. Understands
   context and produces richer fields (chief complaint, follow-up plan) but
   costs money/latency and needs prompt iteration + evaluation.

Running both isn't redundant — the **agreement between them is itself a QA
signal** (see [`qa.py`](clinical_etl/qa.py)): when the fast, free baseline and
the LLM disagree on what's in a note, that's exactly the kind of record a
real clinical data team would want routed to human review.

## Results (gold-set evaluation, n=26)

Hand-labeled 26 MTSamples notes across multiple specialties
([`eval/gold_set.jsonl`](eval/gold_set.jsonl)) and scored both extractors with
fuzzy-matched precision/recall/F1 (see [`eval/evaluate.py`](eval/evaluate.py)):

| Extractor | Diagnoses F1 | Medications F1 | Procedures F1 | **Overall F1** | Mean latency |
|---|---|---|---|---|---|
| Baseline NER (`biomedical-ner-all`) | 0.282 | 0.424 | 0.131 | **0.279** | 952 ms/record |
| LLM (Gemini, structured output) | 0.809 | 0.864 | 0.722 | **0.798** | 1566 ms/record |

The LLM extractor roughly **triples the overall F1** over the traditional NER
baseline, at ~1.6x the latency — the core argument for why this class of
problem benefits from an LLM in the loop, not just classical NLP. Full
per-field precision/recall breakdown: [`eval/results/latest.json`](eval/results/latest.json).

Reproduce with:

```bash
python -m eval.evaluate                       # baseline + LLM
python -m eval.evaluate --baseline-only       # no API key needed
python -m eval.evaluate --llm-delay-seconds 8 # pace requests under a free-tier quota
```

## Architecture

```mermaid
flowchart TB
    subgraph Ingest
        A[MTSamples<br/>Hugging Face datasets] --> B[ingest.py<br/>clean + dedupe + cache]
    end

    B --> C[preprocess.py<br/>spaCy sentence chunking]

    subgraph Extraction["Hybrid extraction (per note)"]
        C --> D[baseline_ner.py<br/>HF biomedical-ner-all]
        C --> E[llm_extractor.py<br/>Gemini structured output]
    end

    D --> F[normalize.py<br/>fuzzy match → ICD-10 / RxNorm demo tables]
    E --> F

    D --> G[qa.py<br/>grounding + agreement + confidence]
    E --> G

    F --> H[(SQLite<br/>pipeline.db)]
    G --> H

    subgraph Orchestration
        I[pipeline.py<br/>async batch, concurrency, checkpoint/resume]
    end
    C -.driven by.-> I
    I -.writes.-> H

    H --> J[api/main.py<br/>FastAPI: /extract /runs/id/metrics /health]
    H --> K[dashboard/app.py<br/>Streamlit observability]
    H --> L[observability/metrics.py<br/>success rate, confidence, PSI drift]
    L --> K

    subgraph Eval["Offline evaluation"]
        M[eval/gold_set.jsonl<br/>26 hand-labeled notes] --> N[eval/evaluate.py<br/>P/R/F1 per extractor]
        D -.scored against.-> N
        E -.scored against.-> N
    end
```

## Features

- **Hybrid extraction** — traditional NER (spaCy + HF Transformers) alongside
  Gemini LLM structured extraction, so you always have a free/fast fallback
  and a quantified basis for choosing between them.
- **Entity normalization** — fuzzy-matches extracted diagnoses/medications
  against local reference tables ([`reference_data/`](clinical_etl/reference_data))
  standing in for ICD-10-CM and RxNorm, via `rapidfuzz`.
- **QA layer** — schema validation, hallucination/grounding checks (is the
  extracted text actually present in the source note?), and cross-extractor
  agreement scoring, rolled into a single per-record confidence score.
- **Batch inference** — async pipeline with bounded concurrency, SQLite
  checkpointing, and resume-by-`run_id` support for large batches
  ([`pipeline.py`](clinical_etl/pipeline.py)).
- **Evaluation harness** — hand-labeled gold set + precision/recall/F1 scoring
  for both extractors, so prompt/model changes are measured, not guessed at.
- **Observability** — structured JSON logging, run-level metrics (success
  rate, mean confidence, latency percentiles, hallucination rate), a
  Population Stability Index (PSI) drift check, and a Streamlit dashboard.
- **API** — FastAPI service for on-demand extraction and run metrics.
- **Dockerized**, with CI that lints, tests, and builds the image on every push.

## Project layout

```
clinical_etl/
  ingest.py            MTSamples loading, cleaning, dedup, local JSONL cache
  preprocess.py        spaCy sentence segmentation + chunking
  schemas.py           Pydantic models used across the whole pipeline
  extract/
    baseline_ner.py    HF biomedical-ner-all baseline extractor
    llm_extractor.py   Gemini structured extraction + retry/backoff
    prompts.py         Versioned prompt templates
  normalize.py         Fuzzy-match entity normalization
  qa.py                Hallucination checks + cross-extractor agreement
  pipeline.py          Async batch orchestration + SQLite checkpointing
  observability/
    logging_config.py  Structured JSON logging
    metrics.py          Run metrics + PSI drift detection
  reference_data/      Demo ICD-10 / RxNorm-style lookup tables
api/main.py            FastAPI service
dashboard/app.py       Streamlit observability dashboard
eval/                  Gold set + evaluation harness
scripts/               CLI entry points (download data, run batch)
tests/                 Mocked unit/integration tests (no network calls)
```

## Setup

Requires Python 3.11+. A Gemini API key is only needed for LLM-based
extraction/eval — the baseline NER extractor, tests, and API health checks
all work without one.

```bash
git clone https://github.com/Jamedw/clinical-etl-pipeline.git
cd clinical-etl-pipeline

python -m venv .venv && source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python -m spacy download en_core_web_sm

cp .env.example .env
# edit .env and add GOOGLE_API_KEY (https://aistudio.google.com/apikey)
```

### Run the pipeline

```bash
python scripts/download_data.py            # cache MTSamples locally
python scripts/run_batch.py --limit 25      # run the hybrid pipeline over 25 notes
streamlit run dashboard/app.py              # visualize the run
uvicorn api.main:app --reload               # on-demand extraction API
```

### Run with Docker

```bash
docker compose up --build
# API:       http://localhost:8000/api/health
# Dashboard: http://localhost:8501
```

### Tests & linting

```bash
pytest                # fully mocked — no API key or network access needed
ruff check .
```

## API

| Endpoint | Method | Description |
|---|---|---|
| `/api/health` | GET | Liveness + whether an LLM API key is configured |
| `/api/extract` | POST | Run the hybrid extraction pipeline on ad-hoc text `{"text": "..."}` |
| `/api/runs/{run_id}/metrics` | GET | Aggregate metrics for a completed batch run |

## Notes on the Gemini free tier

This project was built and evaluated entirely on Gemini's free API tier,
which enforces both a per-minute *and* a per-day request quota, scoped
per-model. Two things worth calling out as they materially shaped the
implementation:

- `langchain-google-genai`'s own internal retry loop will happily burn
  through a tight per-minute quota with nested retries before your own
  backoff logic ever gets a chance — `llm_extractor.py` explicitly sets
  `max_retries=0` on the client and does its own outer backoff instead.
- Free-tier daily quotas are tracked **per model**, not per project — when
  one model's daily quota is exhausted, switching to a different model
  (here, `gemini-flash-lite-latest` instead of `gemini-flash-latest`) is an
  immediate, valid way to keep working rather than waiting for a reset.

## License

MIT — see [LICENSE](LICENSE).
