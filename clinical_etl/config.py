"""Environment-driven settings for the pipeline, API, and dashboard."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest")

HF_NER_MODEL = os.getenv("HF_NER_MODEL", "d4data/biomedical-ner-all")
SPACY_MODEL = os.getenv("SPACY_MODEL", "en_core_web_sm")

PIPELINE_CONCURRENCY = int(os.getenv("PIPELINE_CONCURRENCY", "4"))
PIPELINE_MAX_RETRIES = int(os.getenv("PIPELINE_MAX_RETRIES", "3"))

CLINICAL_ETL_DB = os.getenv("CLINICAL_ETL_DB", str(DATA_DIR / "pipeline.db"))

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501"
    ).split(",")
    if origin.strip()
]

# Local reference tables used as ICD-10 / RxNorm stand-ins for entity resolution.
REFERENCE_DATA_DIR = Path(__file__).resolve().parent / "reference_data"
DIAGNOSIS_CODES_PATH = REFERENCE_DATA_DIR / "diagnosis_codes.csv"
DRUG_ALIASES_PATH = REFERENCE_DATA_DIR / "drug_aliases.csv"

# Fuzzy-match acceptance threshold (0-100, rapidfuzz scale) for normalization.
NORMALIZATION_MATCH_THRESHOLD = int(os.getenv("NORMALIZATION_MATCH_THRESHOLD", "72"))

# Hallucination check: minimum fuzzy-match score (0-100) for an extracted field
# to be considered "grounded" in the source note text.
GROUNDING_MATCH_THRESHOLD = int(os.getenv("GROUNDING_MATCH_THRESHOLD", "60"))


def require_api_key() -> str:
    if not GOOGLE_API_KEY:
        raise ValueError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your "
            "Gemini API key (https://aistudio.google.com/apikey)."
        )
    return GOOGLE_API_KEY
