from ingestion.chunker import chunk_text


def test_chunk_text_returns_content():
    chunks = chunk_text("one two three four five", chunk_size=3, overlap=1)
    assert chunks == ["one two three", "three four five"]


def test_chunk_text_empty_input():
    assert chunk_text("") == []
