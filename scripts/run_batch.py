#!/usr/bin/env python3
"""Run the hybrid extraction pipeline over a batch of MTSamples notes.

Examples:
    python scripts/run_batch.py --limit 50
    python scripts/run_batch.py --limit 50 --run-id demo-run   # resumable
"""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from clinical_etl.config import PIPELINE_CONCURRENCY
from clinical_etl.ingest import load_raw_notes
from clinical_etl.observability.logging_config import configure_logging, get_logger
from clinical_etl.observability.metrics import compute_run_metrics
from clinical_etl.pipeline import load_run_results, run_batch

logger = get_logger(__name__)


def _progress(done: int, total: int) -> None:
    if done % 5 == 0 or done == total:
        print(f"  processed {done}/{total}", flush=True)


async def main_async(limit: int, run_id: str | None, concurrency: int) -> None:
    notes = load_raw_notes(limit=limit)
    print(f"Loaded {len(notes)} notes. Running pipeline (concurrency={concurrency})...")

    final_run_id = await run_batch(
        notes, run_id=run_id, concurrency=concurrency, progress_callback=_progress
    )

    results = load_run_results(final_run_id)
    metrics = compute_run_metrics(final_run_id, results)

    print(f"\nRun `{final_run_id}` complete:")
    print(f"  records:            {metrics.record_count}")
    print(f"  success rate:       {metrics.success_rate:.1%}")
    print(f"  mean confidence:    {metrics.mean_confidence:.3f}")
    print(f"  mean agreement:     {metrics.mean_agreement:.3f}")
    print(f"  hallucination rate: {metrics.hallucination_rate:.1%}")
    print(f"  latency p50/p95:    {metrics.latency_p50_ms:.0f}ms / {metrics.latency_p95_ms:.0f}ms")
    print(f"\nView in the dashboard: streamlit run dashboard/app.py  (select run `{final_run_id}`)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=25, help="Number of notes to process")
    parser.add_argument("--run-id", type=str, default=None, help="Reuse an existing run_id to resume")
    parser.add_argument("--concurrency", type=int, default=PIPELINE_CONCURRENCY)
    args = parser.parse_args()

    configure_logging()
    asyncio.run(main_async(args.limit, args.run_id, args.concurrency))


if __name__ == "__main__":
    main()
