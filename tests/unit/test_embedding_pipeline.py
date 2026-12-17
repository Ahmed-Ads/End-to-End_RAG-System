
import pytest

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.ingestion.embeddings import embed_chunks


class FakeEmbeddings(Embeddings):
    """Provide deterministic embeddings for testing."""

    def __init__(self):
        self.calls = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate predictable vectors for test documents."""

        self.calls.append(len(texts))

        return [
            [float(len(text)), float(index)]
            for index, text in enumerate(texts)
        ]

    def embed_query(self, text: str) -> list[float]:
        """Generate a predictable vector for a test query."""

        return [float(len(text)), 0.0]


def test_embed_chunks_in_batches():
    """Verify chunks are embedded in the expected batch sizes."""

    chunks = [
        Document(page_content=f"Document number {i}")
        for i in range(5)
    ]

    model = FakeEmbeddings()

    embeddings = embed_chunks(
        chunks,
        model,
        batch_size=2,
    )

    assert len(embeddings) == len(chunks)
    assert model.calls == [2, 2, 1]


def test_embed_chunks_preserves_order():
    """Verify embedding order matches the original chunk order."""

    chunks = [
        Document(page_content="First document"),
        Document(page_content="Second document"),
    ]

    embeddings = embed_chunks(
        chunks,
        FakeEmbeddings(),
    )

    assert embeddings[0][0] == float(len("First document"))
    assert embeddings[1][0] == float(len("Second document"))


def test_empty_chunks_return_empty_embeddings():
    """Verify empty input returns an empty list."""

    assert embed_chunks([], FakeEmbeddings()) == []


@pytest.mark.parametrize("batch_size", [0, -1, 101])
def test_invalid_batch_size_raises_error(batch_size):
    """Verify invalid batch sizes are rejected."""

    with pytest.raises(ValueError, match="batch_size"):
        embed_chunks(
            [Document(page_content="Some text")],
            FakeEmbeddings(),
            batch_size=batch_size,
        )


def test_empty_chunk_raises_error():
    """Verify empty chunk content is rejected."""

    chunks = [
        Document(page_content=""),
    ]

    with pytest.raises(ValueError, match="empty text"):
        embed_chunks(chunks, FakeEmbeddings())
