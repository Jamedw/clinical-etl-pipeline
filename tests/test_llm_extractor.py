"""Tests for the Gemini structured-extraction wrapper and its retry logic.

The LangChain chain itself is mocked out (via the `lru_cache`-wrapped
`_get_structured_llm`) so these tests never make a real network call to the
Gemini API.
"""

from __future__ import annotations

import pytest

from clinical_etl.extract import llm_extractor


class FakeChain:
    """Stands in for the `prompt | structured_llm` LangChain runnable."""

    def __init__(self, side_effects: list):
        self._side_effects = list(side_effects)
        self.calls = 0

    def invoke(self, _inputs):
        self.calls += 1
        effect = self._side_effects.pop(0)
        if isinstance(effect, Exception):
            raise effect
        return effect


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    """Retry backoff sleeps real seconds; stub it out so tests stay fast."""
    monkeypatch.setattr(llm_extractor.time, "sleep", lambda _seconds: None)


def test_extract_structured_returns_result_on_first_success(monkeypatch, sample_extraction):
    fake_chain = FakeChain([sample_extraction])
    monkeypatch.setattr(llm_extractor, "_get_structured_llm", lambda: fake_chain)

    result = llm_extractor.extract_structured("some note text")

    assert result == sample_extraction
    assert fake_chain.calls == 1


def test_extract_structured_retries_on_429_then_succeeds(monkeypatch, sample_extraction):
    fake_chain = FakeChain([Exception("429 rate limit exceeded"), sample_extraction])
    monkeypatch.setattr(llm_extractor, "_get_structured_llm", lambda: fake_chain)

    result = llm_extractor.extract_structured("some note text")

    assert result == sample_extraction
    assert fake_chain.calls == 2


def test_extract_structured_does_not_retry_non_429_errors(monkeypatch):
    fake_chain = FakeChain([ValueError("schema validation failed")])
    monkeypatch.setattr(llm_extractor, "_get_structured_llm", lambda: fake_chain)

    with pytest.raises(ValueError, match="schema validation failed"):
        llm_extractor.extract_structured("some note text")

    assert fake_chain.calls == 1


def test_extract_structured_raises_after_exhausting_retries(monkeypatch):
    fake_chain = FakeChain(
        [Exception("429 quota"), Exception("429 quota"), Exception("429 quota")]
    )
    monkeypatch.setattr(llm_extractor, "_get_structured_llm", lambda: fake_chain)

    with pytest.raises(Exception, match="429 quota"):
        llm_extractor.extract_structured("some note text")

    assert fake_chain.calls == 3


def test_extract_structured_validates_dict_like_result(monkeypatch, sample_extraction):
    fake_chain = FakeChain([sample_extraction.model_dump()])
    monkeypatch.setattr(llm_extractor, "_get_structured_llm", lambda: fake_chain)

    result = llm_extractor.extract_structured("some note text")

    assert result == sample_extraction
