#!/usr/bin/env python3
"""One-off script: download + clean MTSamples, write the local JSONL cache.

Run this once before `run_batch.py` (which also triggers it lazily, but
running it explicitly gives clearer progress output for a first-time setup).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from clinical_etl.ingest import CACHE_PATH, load_raw_notes, specialty_counts


def main() -> None:
    notes = load_raw_notes(use_cache=False)
    print(f"Downloaded and cleaned {len(notes)} notes -> {CACHE_PATH}")
    print("Top specialties:")
    for specialty, count in list(specialty_counts(notes).items())[:15]:
        print(f"  {specialty:35s} {count}")


if __name__ == "__main__":
    main()
