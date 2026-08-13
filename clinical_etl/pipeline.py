"""Batch pipeline orchestration: concurrency-bounded inference + checkpointing.

Runs the hybrid extraction (HF baseline + Gemini LLM) + normalization + QA
steps over a batch of notes, with:

- **Bounded concurrency** (`asyncio.Semaphore`) so LLM API rate limits and
  local model inference don't get overwhelmed — a small stand-in for
  "infrastructure for running model inference across large datasets."
- **Checkpoint/resume**: every record is persisted to SQLite as soon as it
  finishes, keyed by `(run_id, note_id)`. Re-running with the same `run_id`
  after an interruption (crash, rate limit exhaustion, Ctrl-C) skips
  already-processed notes instead of redoing the whole batch.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
import uuid
from pathlib import Path

from clinical_etl.config import CLINICAL_ETL_DB, PIPELINE_CONCURRENCY
from clinical_etl.extract.baseline_ner import extract_entities
from clinical_etl.extract.llm_extractor import extract_structured
from clinical_etl.normalize import normalize_all
from clinical_etl.qa import run_qa
from clinical_etl.schemas import PipelineRecordResult, QAResult, RawNote


def _connect() -> sqlite3.Connection:
    Path(CLINICAL_ETL_DB).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(CLINICAL_ETL_DB)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS results (
            run_id TEXT NOT NULL,
            note_id TEXT NOT NULL,
            result_json TEXT NOT NULL,
            created_at REAL NOT NULL,
            PRIMARY KEY (run_id, note_id)
        )
        """
    )
    conn.commit()
    return conn


def _already_processed(conn: sqlite3.Connection, run_id: str) -> set[str]:
    rows = conn.execute("SELECT note_id FROM results WHERE run_id = ?", (run_id,)).fetchall()
    return {r[0] for r in rows}


def _save_result(conn: sqlite3.Connection, run_id: str, result: PipelineRecordResult) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO results (run_id, note_id, result_json, created_at) "
        "VALUES (?, ?, ?, ?)",
        (run_id, result.note_id, result.model_dump_json(), time.time()),
    )
    conn.commit()


def process_note(note: RawNote) -> PipelineRecordResult:
    """Run the full hybrid extraction + normalization + QA pipeline on one note."""
    start = time.perf_counter()
    try:
        baseline_entities = extract_entities(note.transcription)
        llm_extraction = extract_structured(note.transcription)
        normalized = normalize_all(
            llm_extraction.diagnoses, llm_extraction.medications, llm_extraction.procedures
        )
        qa_result = run_qa(llm_extraction, baseline_entities, note.transcription)
        status, error = "ok", None
    except Exception as exc:  # noqa: BLE001 - isolate per-note failures in a batch run
        baseline_entities, llm_extraction, normalized = [], None, []
        qa_result = QAResult(schema_valid=False, confidence=0.0, notes=[f"Pipeline error: {exc}"])
        status, error = "error", str(exc)

    latency_ms = (time.perf_counter() - start) * 1000
    return PipelineRecordResult(
        note_id=note.note_id,
        specialty=note.specialty,
        baseline_entities=baseline_entities,
        llm_extraction=llm_extraction,
        normalized_entities=normalized,
        qa=qa_result,
        latency_ms=latency_ms,
        status=status,
        error=error,
    )


async def run_batch(
    notes: list[RawNote],
    run_id: str | None = None,
    concurrency: int = PIPELINE_CONCURRENCY,
    progress_callback=None,
) -> str:
    """Process `notes` concurrently, checkpointing to SQLite as each completes.

    Safe to interrupt and re-run with the same `run_id` — already-processed
    note_ids are skipped. Returns the `run_id` (generated if not provided).
    """
    run_id = run_id or str(uuid.uuid4())
    conn = _connect()
    done = _already_processed(conn, run_id)
    pending = [n for n in notes if n.note_id not in done]

    semaphore = asyncio.Semaphore(concurrency)
    loop = asyncio.get_event_loop()
    completed = 0

    async def _worker(note: RawNote) -> None:
        nonlocal completed
        async with semaphore:
            result = await loop.run_in_executor(None, process_note, note)
            _save_result(conn, run_id, result)
            completed += 1
            if progress_callback:
                progress_callback(completed, len(pending))

    await asyncio.gather(*(_worker(n) for n in pending))
    conn.close()
    return run_id


def load_run_results(run_id: str) -> list[PipelineRecordResult]:
    conn = _connect()
    rows = conn.execute(
        "SELECT result_json FROM results WHERE run_id = ?", (run_id,)
    ).fetchall()
    conn.close()
    return [PipelineRecordResult.model_validate(json.loads(r[0])) for r in rows]


def list_run_ids() -> list[str]:
    conn = _connect()
    rows = conn.execute(
        "SELECT DISTINCT run_id FROM results ORDER BY MIN(created_at) DESC "
        "GROUP BY run_id"
    ).fetchall()
    conn.close()
    return [r[0] for r in rows]
