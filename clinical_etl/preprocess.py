"""spaCy-based preprocessing: sentence segmentation and length-bounded chunking.

The HF token-classification model has a 512-token limit, and long MTSamples
transcriptions routinely exceed that. Rather than truncating (and silently
dropping entities from the back half of a note), we segment on sentence
boundaries and greedily pack sentences into chunks under a character budget,
so downstream extractors can process arbitrarily long notes.
"""

from __future__ import annotations

from functools import lru_cache

_nlp = None


@lru_cache(maxsize=1)
def _get_spacy_model():
    import spacy

    from clinical_etl.config import SPACY_MODEL

    try:
        return spacy.load(SPACY_MODEL, disable=["ner", "lemmatizer"])
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model '{SPACY_MODEL}' is not installed. Run: "
            f"python -m spacy download {SPACY_MODEL}"
        ) from exc


def split_sentences(text: str) -> list[str]:
    """Split text into sentences using spaCy's sentencizer."""
    nlp = _get_spacy_model()
    doc = nlp(text)
    return [sent.text.strip() for sent in doc.sents if sent.text.strip()]


def chunk_text(text: str, max_chars: int = 1600) -> list[str]:
    """Greedily pack sentences into chunks no longer than `max_chars`.

    Chunking on sentence boundaries (rather than a fixed character window)
    avoids splitting an entity span across two chunks.
    """
    sentences = split_sentences(text)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        sentence_len = len(sentence) + 1
        if current and current_len + sentence_len > max_chars:
            chunks.append(" ".join(current))
            current = []
            current_len = 0
        current.append(sentence)
        current_len += sentence_len

    if current:
        chunks.append(" ".join(current))

    return chunks or [text]
