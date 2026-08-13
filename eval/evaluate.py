"""Evaluation harness: precision / recall / F1 for the HF NER baseline vs.
the Gemini LLM extraction, against a hand-labeled gold set.

Usage:
    python -m eval.evaluate                 # LLM + baseline
    python -m eval.evaluate --baseline-only # skip Gemini calls (no API key needed)

Matching is fuzzy (rapidfuzz token_set_ratio >= MATCH_THRESHOLD) rather than
exact string match, since both extractors paraphrase slightly (e.g. "high
blood pressure" vs. "hypertension") — this mirrors how a real clinical NLP
eval would score partial credit for a correct concept phrased differently.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rapidfuzz import fuzz

from clinical_etl.schemas import EntityType, StructuredExtraction

GOLD_SET_PATH = Path(__file__).resolve().parent / "gold_set.jsonl"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
MATCH_THRESHOLD = 80


@dataclass
class FieldScore:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


@dataclass
class EvalResult:
    per_field: dict[str, FieldScore] = field(default_factory=dict)
    n_records: int = 0
    n_errors: int = 0
    latency_ms: list[float] = field(default_factory=list)

    def overall_f1(self) -> float:
        scores = [s.f1 for s in self.per_field.values()]
        return sum(scores) / len(scores) if scores else 0.0


def _load_gold_set() -> list[dict]:
    with GOLD_SET_PATH.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _fuzzy_match_lists(predicted: list[str], gold: list[str]) -> FieldScore:
    score = FieldScore()
    matched_gold = set()
    for p in predicted:
        best_idx, best_ratio = None, 0
        for i, g in enumerate(gold):
            if i in matched_gold:
                continue
            ratio = fuzz.token_set_ratio(p.lower(), g.lower())
            if ratio > best_ratio:
                best_idx, best_ratio = i, ratio
        if best_ratio >= MATCH_THRESHOLD:
            score.tp += 1
            matched_gold.add(best_idx)
        else:
            score.fp += 1
    score.fn = len(gold) - len(matched_gold)
    return score


def _accumulate(total: dict[str, FieldScore], field_name: str, partial: FieldScore) -> None:
    running = total.setdefault(field_name, FieldScore())
    running.tp += partial.tp
    running.fp += partial.fp
    running.fn += partial.fn


def _baseline_extraction_as_lists(text: str) -> dict[str, list[str]]:
    from clinical_etl.extract.baseline_ner import extract_entities

    entities = extract_entities(text)
    return {
        "diagnoses": [e.text for e in entities if e.label == EntityType.DIAGNOSIS],
        "medications": [e.text for e in entities if e.label == EntityType.MEDICATION],
        "procedures": [e.text for e in entities if e.label == EntityType.PROCEDURE],
    }


def evaluate_extractor(records: list[dict], mode: str, request_delay_s: float = 0.0) -> EvalResult:
    """mode: 'baseline' or 'llm'

    `request_delay_s` paces requests between records — useful for the LLM
    mode against a free-tier API quota (e.g. Gemini's free tier caps at a
    handful of requests/minute per model), where the SDK's own retry/backoff
    isn't enough to avoid tripping the per-minute limit across a full batch.
    """
    result = EvalResult()
    for i, record in enumerate(records):
        if i > 0 and request_delay_s > 0:
            time.sleep(request_delay_s)
        text = record["transcription"]
        gold = record["gold"]
        start = time.perf_counter()
        try:
            if mode == "baseline":
                predicted = _baseline_extraction_as_lists(text)
            else:
                from clinical_etl.extract.llm_extractor import extract_structured

                extraction: StructuredExtraction = extract_structured(text)
                predicted = {
                    "diagnoses": extraction.diagnoses,
                    "medications": extraction.medications,
                    "procedures": extraction.procedures,
                }
        except Exception as exc:  # noqa: BLE001
            print(f"  [{mode}] error on {record['note_id']}: {exc}", file=sys.stderr)
            result.n_errors += 1
            continue
        finally:
            result.latency_ms.append((time.perf_counter() - start) * 1000)

        result.n_records += 1
        for field_name in ("diagnoses", "medications", "procedures"):
            partial = _fuzzy_match_lists(predicted[field_name], gold[field_name])
            _accumulate(result.per_field, field_name, partial)

    return result


def print_report(name: str, result: EvalResult) -> None:
    print(f"\n=== {name} ({result.n_records} records evaluated, {result.n_errors} errors) ===")
    for field_name, score in result.per_field.items():
        print(
            f"  {field_name:12s}  P={score.precision:.3f}  R={score.recall:.3f}  "
            f"F1={score.f1:.3f}  (tp={score.tp}, fp={score.fp}, fn={score.fn})"
        )
    print(f"  {'OVERALL':12s}  F1={result.overall_f1():.3f}")
    if result.latency_ms:
        avg_latency = sum(result.latency_ms) / len(result.latency_ms)
        print(f"  mean latency: {avg_latency:.0f} ms/record")


def _to_json(result: EvalResult) -> dict:
    return {
        "n_records": result.n_records,
        "n_errors": result.n_errors,
        "overall_f1": round(result.overall_f1(), 4),
        "mean_latency_ms": round(
            sum(result.latency_ms) / len(result.latency_ms), 2
        )
        if result.latency_ms
        else 0.0,
        "per_field": {
            name: {
                "precision": round(s.precision, 4),
                "recall": round(s.recall, 4),
                "f1": round(s.f1, 4),
                "tp": s.tp,
                "fp": s.fp,
                "fn": s.fn,
            }
            for name, s in result.per_field.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Skip the Gemini LLM extractor (no API key required)",
    )
    parser.add_argument(
        "--llm-delay-seconds",
        type=float,
        default=0.0,
        help="Delay between LLM requests, to stay under a free-tier rate limit",
    )
    args = parser.parse_args()

    records = _load_gold_set()
    print(f"Loaded {len(records)} gold-labeled records from {GOLD_SET_PATH}")

    baseline_result = evaluate_extractor(records, "baseline")
    print_report("Baseline (Hugging Face biomedical-ner-all)", baseline_result)

    output = {"baseline": _to_json(baseline_result)}

    if not args.baseline_only:
        llm_result = evaluate_extractor(records, "llm", request_delay_s=args.llm_delay_seconds)
        print_report("LLM (Gemini structured extraction)", llm_result)
        output["llm"] = _to_json(llm_result)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(f"\nWrote results to {out_path}")


if __name__ == "__main__":
    main()
