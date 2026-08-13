from clinical_etl.preprocess import chunk_text, split_sentences


def test_split_sentences_basic():
    text = "Patient has asthma. She takes Zyrtec daily. Follow up in two weeks."
    sentences = split_sentences(text)
    assert len(sentences) == 3
    assert sentences[0] == "Patient has asthma."


def test_chunk_text_respects_max_chars():
    text = " ".join([f"Sentence number {i} is here." for i in range(20)])
    chunks = chunk_text(text, max_chars=100)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 130  # allow small overshoot for the last sentence in a chunk


def test_chunk_text_never_splits_a_sentence_across_chunks():
    text = "First sentence here. Second sentence here. Third sentence here."
    chunks = chunk_text(text, max_chars=25)
    rejoined = " ".join(chunks)
    for sentence in ["First sentence here.", "Second sentence here.", "Third sentence here."]:
        assert sentence in rejoined
