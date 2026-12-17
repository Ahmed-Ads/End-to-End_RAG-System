
import pytest

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.retrieval.retriever import Retriever
from src.vector_store.chroma_store import ChromaVectorStore


class FakeEmbeddingModel(Embeddings):
    """Provide deterministic embeddings for testing."""

    def __init__(self):
        """Initialize the fake model."""

        self.last_query = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Return fixed embeddings for documents."""

        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        """Return a fixed embedding and record the query."""

        self.last_query = text
        return [1.0, 0.0]


@pytest.fixture
def embedding_model():
    """Create a fake embedding model."""

    return FakeEmbeddingModel()


@pytest.fixture
def vector_store(tmp_path):
    """Create an isolated Chroma collection."""

    return ChromaVectorStore(
        persist_directory=tmp_path / "chroma_db",
    )


@pytest.fixture
def retriever(embedding_model, vector_store):
    """Create a retriever with its dependencies."""

    return Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
    )


def test_retrieve_returns_relevant_chunks(
    retriever,
    vector_store,
    embedding_model,
):
    """Verify that the retriever returns relevant chunks."""

    chunks = [
        Document(
            page_content="Machine learning",
            metadata={"chunk_id": "chunk-1"},
        ),
        Document(
            page_content="Neural networks",
            metadata={"chunk_id": "chunk-2"},
        ),
    ]

    embeddings = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]

    vector_store.add_embeddings(chunks, embeddings)

    results = retriever.retrieve(
        "Explain machine learning",
        k=1,
    )

    assert len(results) == 1
    assert results[0][0].page_content == "Machine learning"
    assert embedding_model.last_query == "Explain machine learning"


def test_retrieve_applies_metadata_filter(
    retriever,
    vector_store,
):
    """Verify that metadata filters reach the vector store."""

    chunks = [
        Document(
            page_content="First book content",
            metadata={
                "chunk_id": "chunk-1",
                "document_id": "book-1",
            },
        ),
        Document(
            page_content="Second book content",
            metadata={
                "chunk_id": "chunk-2",
                "document_id": "book-2",
            },
        ),
    ]

    embeddings = [
        [1.0, 0.0],
        [0.9, 0.1],
    ]

    vector_store.add_embeddings(chunks, embeddings)

    results = retriever.retrieve(
        "Find relevant content",
        where={"document_id": "book-2"},
    )

    assert len(results) == 1
    assert results[0][0].page_content == "Second book content"


def test_retrieve_empty_query_raises_error(retriever):
    """Verify that empty queries are rejected."""

    with pytest.raises(ValueError, match="cannot be empty"):
        retriever.retrieve("   ")


def test_retrieve_invalid_k_raises_error(retriever):
    """Verify that k must be a positive integer."""

    with pytest.raises(ValueError, match="positive integer"):
        retriever.retrieve(
            "Machine learning",
            k=0,
        )


def test_invalid_embedding_model_raises_type_error(vector_store):
    """Verify that an invalid embedding model is rejected."""

    with pytest.raises(TypeError, match="embedding_model"):
        Retriever(
            embedding_model=None,
            vector_store=vector_store,
        )


def test_invalid_vector_store_raises_type_error(embedding_model):
    """Verify that an invalid vector store is rejected."""

    with pytest.raises(TypeError, match="vector_store"):
        Retriever(
            embedding_model=embedding_model,
            vector_store=None,
        )
        
def test_retrieve_forwards_embedding_and_parameters(
    retriever,
    vector_store,
    embedding_model,
    monkeypatch,
):
    """Verify embedding generation and search parameters are forwarded."""

    captured = {}

    original_embed_query = embedding_model.embed_query

    def track_embedding(query):
        """Track the number of embedding calls."""

        captured["embedding_calls"] = captured.get("embedding_calls", 0) + 1
        return original_embed_query(query)

    def fake_search(query_embedding, *, k, where):
        """Capture the arguments passed to vector search."""

        captured["query_embedding"] = query_embedding
        captured["k"] = k
        captured["where"] = where
        return []

    monkeypatch.setattr(embedding_model, "embed_query", track_embedding)
    monkeypatch.setattr(vector_store, "search_by_embedding", fake_search)

    filters = {"document_id": "book-1"}

    results = retriever.retrieve(
        "Machine learning",
        k=10,
        where=filters,
    )

    assert results == []
    assert captured["embedding_calls"] == 1
    assert captured["query_embedding"] == [1.0, 0.0]
    assert captured["k"] == 10
    assert captured["where"] == filters