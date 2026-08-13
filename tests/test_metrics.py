from clinical_etl.observability.metrics import compute_psi, compute_run_metrics, interpret_psi
from clinical_etl.schemas import PipelineRecordResult, QAResult


def _result(note_id, specialty, confidence, agreement, status="ok", flags=None, latency=10.0):
    return PipelineRecordResult(
        note_id=note_id,
        specialty=specialty,
        qa=QAResult(confidence=confidence, agreement_score=agreement, hallucination_flags=flags or []),
        status=status,
        latency_ms=latency,
    )


def test_compute_run_metrics_empty():
    metrics = compute_run_metrics("run1", [])
    assert metrics.record_count == 0
    assert metrics.success_rate == 0.0


def test_compute_run_metrics_basic():
    results = [
        _result("n1", "Cardiology", 0.9, 0.8),
        _result("n2", "Cardiology", 0.7, 0.6, flags=["diagnoses: 'x'"]),
        _result("n3", "Neurology", 0.0, 0.0, status="error"),
    ]
    metrics = compute_run_metrics("run1", results)
    assert metrics.record_count == 3
    assert round(metrics.success_rate, 4) == round(2 / 3, 4)
    assert metrics.hallucination_rate == 0.5  # 1 of 2 successful records
    assert metrics.specialty_distribution == {"Cardiology": 2, "Neurology": 1}


def test_compute_psi_identical_distributions_is_zero():
    dist = {"A": 50, "B": 50}
    assert compute_psi(dist, dist) == 0.0


def test_compute_psi_detects_shift():
    baseline = {"A": 90, "B": 10}
    current = {"A": 10, "B": 90}
    psi = compute_psi(baseline, current)
    assert psi > 0.25
    assert interpret_psi(psi) == "significant shift — likely a real distribution change"


def test_interpret_psi_thresholds():
    assert interpret_psi(0.05) == "no significant shift"
    assert interpret_psi(0.15) == "moderate shift — worth investigating"
