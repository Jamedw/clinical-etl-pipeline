"""LLM-based structured extraction via Gemini (LangChain structured output).

Mirrors the retry/backoff pattern already proven in `rag-app`'s `rag.py`
(exponential backoff specifically on HTTP 429 rate-limit errors), and uses
LangChain's `with_structured_output` to bind Gemini's response directly to
the `StructuredExtraction` Pydantic schema instead of hand-parsing JSON.
"""

from __future__ import annotations

import time
from functools import lru_cache

from clinical_etl.config import GEMINI_MODEL, PIPELINE_MAX_RETRIES, require_api_key
from clinical_etl.extract.prompts import EXTRACTION_SYSTEM_PROMPT, EXTRACTION_USER_TEMPLATE
from clinical_etl.schemas import StructuredExtraction


@lru_cache(maxsize=1)
def _get_structured_llm():
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_google_genai import ChatGoogleGenerativeAI

    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=require_api_key(),
        temperature=0.0,
        # Disable LangChain's own internal retry loop: on a tight free-tier
        # per-minute quota, nested retries burn through the quota faster than
        # our own outer `_invoke_with_retry` backoff can recover from.
        max_retries=0,
    )
    structured_llm = llm.with_structured_output(StructuredExtraction)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", EXTRACTION_SYSTEM_PROMPT),
            ("human", EXTRACTION_USER_TEMPLATE),
        ]
    )
    return prompt | structured_llm


def _invoke_with_retry(chain, note_text: str, max_retries: int = PIPELINE_MAX_RETRIES):
    """Retry with exponential backoff on 429s.

    Free-tier Gemini quotas (a handful of requests/minute) need longer waits
    than a typical API rate limit, so the backoff here (up to ~48s) is more
    generous than the 2**attempt used in rag-app's simpler retry loop.
    """
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            return chain.invoke({"note_text": note_text})
        except Exception as exc:  # noqa: BLE001 - re-raised below if not retryable
            last_error = exc
            if "429" in str(exc) and attempt < max_retries - 1:
                time.sleep(min(3 * (2**attempt), 48))
                continue
            raise
    raise last_error  # type: ignore[misc]


def extract_structured(note_text: str) -> StructuredExtraction:
    """Run the Gemini structured-extraction chain on a single note."""
    chain = _get_structured_llm()
    result = _invoke_with_retry(chain, note_text)
    if isinstance(result, StructuredExtraction):
        return result
    # Defensive fallback in case the provider returns a dict-like object.
    return StructuredExtraction.model_validate(result)
