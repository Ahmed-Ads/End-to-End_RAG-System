import math
import pytest
from unittest.mock import Mock

from src.ingestion.embeddings import GeminiEmbeddingModel, embed_chunks
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings



class FakeEmbeddingModel(Embeddings):
    """Provide deterministic embeddings for unit tests."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Return a fixed-size vector for each input text."""
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        """Return a fixed query embedding."""
        return [0.1, 0.2, 0.3]

@pytest.fixture(scope="module")
def embedding_model():
    return GeminiEmbeddingModel()

def test_embedding_model_passes_api_key_to_client(monkeypatch):
    """Pass the API key to the Gemini embedding client."""

    mock_client = Mock()
    client_factory = Mock(return_value=mock_client)

    monkeypatch.setattr(
        "src.ingestion.embeddings.GoogleGenerativeAIEmbeddings",
        client_factory,
    )

    instance = GeminiEmbeddingModel(
        model="test-model",
        google_api_key="test-api-key",
    )

    client_factory.assert_called_once_with(
        model="test-model",
        google_api_key="test-api-key",
    )

    assert instance.client is mock_client


@pytest.mark.parametrize("api_key", ["", "   ", 123])
def test_embedding_model_rejects_invalid_api_key(monkeypatch, api_key):
    """Reject invalid API keys before creating the client."""

    client_factory = Mock()

    monkeypatch.setattr(
        "src.ingestion.embeddings.GoogleGenerativeAIEmbeddings",
        client_factory,
    )

    with pytest.raises(ValueError, match="Google API key"):
        GeminiEmbeddingModel(google_api_key=api_key)

    client_factory.assert_not_called()

def test_embed_documents(embedding_model):
    texts = [
        "Machine learning is a field of artificial intelligence.",
        "Neural networks learn patterns from data.",
    ]

    embeddings = embedding_model.embed_documents(texts)

    assert len(embeddings) == len(texts)
    assert all(len(vector) > 0 for vector in embeddings)

    for vector in embeddings:
        assert all(math.isfinite(value) for value in vector)


def test_embed_query(embedding_model):
    query = "What is machine learning?"

    embedding = embedding_model.embed_query(query)

    assert len(embedding) > 0
    assert all(math.isfinite(value) for value in embedding)


def test_embedding_dimensions_match(embedding_model):
    document_embedding = embedding_model.embed_documents(
        ["Machine learning"]
    )[0]

    query_embedding = embedding_model.embed_query(
        "What is machine learning?"
    )

    assert len(document_embedding) == 3072
    assert len(query_embedding) == 3072
    assert len(document_embedding) == len(query_embedding)
    
    

def test_embed_chunks_returns_embeddings():
    """Verify that every chunk receives an embedding."""

    chunks = [
        Document(page_content="Machine learning content."),
        Document(page_content="Deep learning content."),
    ]

    embeddings = embed_chunks(chunks, FakeEmbeddingModel())

    assert len(embeddings) == len(chunks)
    assert all(len(vector) == 3 for vector in embeddings)


def test_embed_chunks_processes_batches():
    """Verify that chunks are processed in the requested batch sizes."""

    class TrackingEmbeddingModel(FakeEmbeddingModel):
        def __init__(self):
            self.batch_sizes = []

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            self.batch_sizes.append(len(texts))
            return super().embed_documents(texts)

    model = TrackingEmbeddingModel()

    chunks = [
        Document(page_content=f"Chunk {index}")
        for index in range(5)
    ]

    embed_chunks(chunks, model, batch_size=2)

    assert model.batch_sizes == [2, 2, 1]


def test_embed_chunks_rejects_empty_content():
    """Reject chunks containing empty text."""

    chunks = [Document(page_content="   ")]

    with pytest.raises(ValueError, match="empty text"):
        embed_chunks(chunks, FakeEmbeddingModel())


def test_embed_chunks_rejects_invalid_batch_size():
    """Reject batch sizes outside the supported range."""

    chunks = [Document(page_content="Some content.")]

    with pytest.raises(ValueError):
        embed_chunks(chunks, FakeEmbeddingModel(), batch_size=0)


def test_embed_chunks_rejects_inconsistent_dimensions():
    """Reject embeddings with inconsistent vector dimensions."""

    class InconsistentEmbeddingModel(FakeEmbeddingModel):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [
                [0.1, 0.2, 0.3] if index == 0 else [0.1, 0.2]
                for index, _ in enumerate(texts)
            ]

    chunks = [
        Document(page_content="First chunk."),
        Document(page_content="Second chunk."),
    ]

    with pytest.raises(RuntimeError, match="dimensions"):
        embed_chunks(chunks, InconsistentEmbeddingModel())


def test_embed_chunks_rejects_empty_embedding():
    """Reject empty embedding vectors."""

    class EmptyEmbeddingModel(FakeEmbeddingModel):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[] for _ in texts]

    chunks = [Document(page_content="Machine learning.")]

    with pytest.raises(RuntimeError, match="empty embedding"):
        embed_chunks(chunks, EmptyEmbeddingModel())


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_embed_chunks_rejects_non_finite_values(invalid_value):
    """Reject embedding vectors containing non-finite values."""

    class InvalidEmbeddingModel(FakeEmbeddingModel):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[0.1, invalid_value, 0.3] for _ in texts]

    chunks = [Document(page_content="Machine learning.")]

    with pytest.raises(RuntimeError, match="non-finite"):
        embed_chunks(chunks, InvalidEmbeddingModel())


def test_embed_chunks_rejects_embedding_count_mismatch():
    """Reject a different number of embeddings than input chunks."""

    class MismatchedEmbeddingModel(FakeEmbeddingModel):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[0.1, 0.2, 0.3]]

    chunks = [
        Document(page_content="First chunk."),
        Document(page_content="Second chunk."),
    ]

    with pytest.raises(RuntimeError, match="does not match"):
        embed_chunks(chunks, MismatchedEmbeddingModel())


def test_embedding_model_rejects_empty_model_name():
    """Reject an empty model name."""
    with pytest.raises(ValueError, match="Model must be a non-empty string"):
        GeminiEmbeddingModel(model="")


def test_embedding_model_rejects_whitespace_model_name():
    """Reject a whitespace-only model name."""
    with pytest.raises(ValueError, match="Model must be a non-empty string"):
        GeminiEmbeddingModel(model="   ")
        
        
@pytest.mark.parametrize("invalid_value", ["0.5", None, True])
def test_embed_chunks_rejects_non_numeric_values(invalid_value):
    """Reject embedding vectors containing non-numeric values."""

    class InvalidEmbeddingModel(FakeEmbeddingModel):
        """Return an embedding containing an invalid value."""

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            """Return a vector containing the supplied invalid value."""
            return [[0.1, invalid_value, 0.3] for _ in texts]

    chunks = [
        Document(page_content="Machine learning")
    ]

    with pytest.raises(RuntimeError, match="non-numeric values"):
        embed_chunks(chunks, InvalidEmbeddingModel())
        
@pytest.mark.parametrize("invalid_vector", [0.5, "invalid"])
def test_embed_chunks_rejects_invalid_vector_structure(invalid_vector):
    """Reject embedding outputs that are not lists or tuples."""

    class InvalidStructureModel(FakeEmbeddingModel):
        """Return an embedding with an invalid structure."""

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            """Return an invalid embedding structure."""
            return [invalid_vector for _ in texts]

    chunks = [Document(page_content="Machine learning")]

    with pytest.raises(
        RuntimeError,
        match="invalid or empty embedding vector",
    ):
        embed_chunks(chunks, InvalidStructureModel())


def test_embed_chunks_rejects_empty_vector():
    """Reject empty embedding vectors."""

    class EmptyVectorModel(FakeEmbeddingModel):
        """Return empty embedding vectors."""

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            """Return one empty vector per input text."""
            return [[] for _ in texts]

    chunks = [Document(page_content="Machine learning")]

    with pytest.raises(
        RuntimeError,
        match="invalid or empty embedding vector",
    ):
        embed_chunks(chunks, EmptyVectorModel())