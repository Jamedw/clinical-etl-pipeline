"""Streamlit observability dashboard for pipeline runs.

Internal tool for monitoring/observability and iterative model improvement,
as called out in the JD. Reads directly from the pipeline's SQLite results
store — no separate metrics pipeline to keep in sync.

Run with: streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import plotly.express as px
import streamlit as st

from clinical_etl.observability.metrics import (
    compute_psi,
    compute_run_metrics,
    interpret_psi,
    specialty_distribution,
)
from clinical_etl.pipeline import list_run_ids, load_run_results

st.set_page_config(page_title="Clinical ETL Observability", layout="wide")
st.title("Clinical Text ETL — Observability Dashboard")

run_ids = list_run_ids()
if not run_ids:
    st.info(
        "No pipeline runs found yet. Run `python scripts/run_batch.py --limit 50` "
        "first, then reload this page."
    )
    st.stop()

col_a, col_b = st.columns(2)
run_id = col_a.selectbox("Run", run_ids, index=0)
compare_run_id = col_b.selectbox(
    "Compare against (drift baseline)", ["(none)"] + run_ids, index=0
)

results = load_run_results(run_id)
metrics = compute_run_metrics(run_id, results)

st.subheader(f"Run `{run_id}` — {metrics.record_count} records")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Success rate", f"{metrics.success_rate:.1%}")
m2.metric("Mean confidence", f"{metrics.mean_confidence:.2f}")
m3.metric("Mean agreement", f"{metrics.mean_agreement:.2f}")
m4.metric("Hallucination rate", f"{metrics.hallucination_rate:.1%}")
m5.metric("p95 latency", f"{metrics.latency_p95_ms:.0f} ms")

st.markdown("### Specialty distribution")
dist_df = pd.DataFrame(
    list(metrics.specialty_distribution.items()), columns=["specialty", "count"]
)
if not dist_df.empty:
    fig = px.bar(dist_df, x="specialty", y="count")
    st.plotly_chart(fig, use_container_width=True)

if compare_run_id != "(none)" and compare_run_id != run_id:
    baseline_results = load_run_results(compare_run_id)
    baseline_dist = specialty_distribution(baseline_results)
    current_dist = specialty_distribution(results)
    psi = compute_psi(baseline_dist, current_dist)
    st.markdown("### Drift check (Population Stability Index)")
    st.write(
        f"PSI vs. run `{compare_run_id}`: **{psi}** — {interpret_psi(psi)}"
    )

st.markdown("### Records needing review")
low_confidence = [r for r in results if r.status == "ok" and r.qa.confidence < 0.6]
if low_confidence:
    review_df = pd.DataFrame(
        [
            {
                "note_id": r.note_id,
                "specialty": r.specialty,
                "confidence": r.qa.confidence,
                "agreement": r.qa.agreement_score,
                "hallucination_flags": "; ".join(r.qa.hallucination_flags),
                "notes": "; ".join(r.qa.notes),
            }
            for r in low_confidence
        ]
    ).sort_values("confidence")
    st.dataframe(review_df, use_container_width=True)
else:
    st.write("No low-confidence records in this run.")

st.markdown("### Sample extraction")
ok_results = [r for r in results if r.status == "ok" and r.llm_extraction]
if ok_results:
    selected = st.selectbox(
        "Note", [r.note_id for r in ok_results], key="sample_note"
    )
    record = next(r for r in ok_results if r.note_id == selected)
    left, right = st.columns(2)
    with left:
        st.markdown("**LLM structured extraction**")
        st.json(record.llm_extraction.model_dump())
        st.markdown("**QA**")
        st.json(record.qa.model_dump())
    with right:
        st.markdown("**Baseline NER entities**")
        st.json([e.model_dump() for e in record.baseline_entities])
        st.markdown("**Normalized entities**")
        st.json([e.model_dump() for e in record.normalized_entities])
