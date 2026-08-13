"""Run-level metrics and a simple distribution-drift check.

`compute_run_metrics` turns a batch of `PipelineRecordResult`s into the
success-rate / confidence / latency / hallucination numbers surfaced by both
the FastAPI `/runs/{id}/metrics` endpoint and the Streamlit dashboard.

`compute_psi` implements Population Stability Index — a standard, simple
drift-detection statistic — over the specialty distribution across two runs,
as a lightweight stand-in for the "quality benchmarking and drift detection"
bonus point in the JD. It's intentionally simple (no scipy dependency) but
uses the real, standard PSI formula and thresholds used in production ML
monitoring.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter

from clinical_etl.schemas import PipelineRecordResult, RunMetricsResponse


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    quantiles = statistics.quantiles(values, n=100, method="inclusive")
    idx = min(max(int(pct) - 1, 0), len(quantiles) - 1)
    return quantiles[idx]


def specialty_distribution(results: list[PipelineRecordResult]) -> dict[str, int]:
    counts = Counter(r.specialty or "Unknown" for r in results)
    return dict(counts.most_common())


def compute_run_metrics(run_id: str, results: list[PipelineRecordResult]) -> RunMetricsResponse:
    n = len(results)
    if n == 0:
        return RunMetricsResponse(
            run_id=run_id,
            record_count=0,
            success_rate=0.0,
            mean_confidence=0.0,
            mean_agreement=0.0,
            hallucination_rate=0.0,
            latency_p50_ms=0.0,
            latency_p95_ms=0.0,
            specialty_distribution={},
        )

    successes = [r for r in results if r.status == "ok"]
    success_rate = len(successes) / n
    mean_confidence = (
        sum(r.qa.confidence for r in successes) / len(successes) if successes else 0.0
    )
    mean_agreement = (
        sum(r.qa.agreement_score for r in successes) / len(successes) if successes else 0.0
    )
    records_with_flags = sum(1 for r in successes if r.qa.hallucination_flags)
    hallucination_rate = records_with_flags / len(successes) if successes else 0.0

    latencies = [r.latency_ms for r in results]

    return RunMetricsResponse(
        run_id=run_id,
        record_count=n,
        success_rate=round(success_rate, 4),
        mean_confidence=round(mean_confidence, 4),
        mean_agreement=round(mean_agreement, 4),
        hallucination_rate=round(hallucination_rate, 4),
        latency_p50_ms=round(_percentile(latencies, 50), 2),
        latency_p95_ms=round(_percentile(latencies, 95), 2),
        specialty_distribution=specialty_distribution(results),
    )


def compute_psi(baseline_counts: dict[str, int], current_counts: dict[str, int]) -> float:
    """Population Stability Index between two categorical distributions.

    PSI < 0.1  -> no significant shift
    0.1 - 0.25 -> moderate shift, worth investigating
    > 0.25     -> significant shift, likely a real distribution change
    """
    categories = set(baseline_counts) | set(current_counts)
    baseline_total = sum(baseline_counts.values()) or 1
    current_total = sum(current_counts.values()) or 1

    epsilon = 1e-4
    psi = 0.0
    for category in categories:
        base_pct = max(baseline_counts.get(category, 0) / baseline_total, epsilon)
        curr_pct = max(current_counts.get(category, 0) / current_total, epsilon)
        psi += (curr_pct - base_pct) * math.log(curr_pct / base_pct)

    return round(psi, 4)


def interpret_psi(psi: float) -> str:
    if psi < 0.1:
        return "no significant shift"
    if psi < 0.25:
        return "moderate shift — worth investigating"
    return "significant shift — likely a real distribution change"
