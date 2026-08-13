from clinical_etl.ingest import _clean_text


def test_clean_text_collapses_whitespace():
    assert _clean_text("Hello   \t  world") == "Hello world"


def test_clean_text_collapses_blank_lines():
    assert _clean_text("Line one\n\n\n\nLine two") == "Line one\n\nLine two"


def test_clean_text_none_passthrough():
    assert _clean_text(None) is None


def test_clean_text_empty_string_becomes_none():
    assert _clean_text("   ") is None
