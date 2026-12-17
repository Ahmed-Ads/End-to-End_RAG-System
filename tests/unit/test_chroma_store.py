
import pytest

from langchain_core.documents import Document

from src.vector_store.chroma_store import ChromaVectorStore


def make_chunk(chunk_id, text):
    """Create a sample document chunk for testing."""

    return Document(
        page_content=text,
        metadata={
            "chunk_id": chunk_id,
            "document_id": "test-book",
            "page": 1,
            "optional_field": None,
        },
    )


@pytest.fixture
def vector_store(tmp_path):
    """Create an isolated Chroma store for each test."""

    return ChromaVectorStore(
        persist_directory=tmp_path / "chroma_db",
    )


def test_store_embeddings(vector_store):
    """Verify embeddings, documents, and metadata are stored."""

    chunks = [
        make_chunk("chunk-1", "Machine learning"),
        make_chunk("chunk-2", "Neural networks"),
    ]

    embeddings = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    stored_count = vector_store.add_embeddings(
        chunks,
        embeddings,
        batch_size=1,
    )

    assert stored_count == 2
    assert vector_store.count() == 2

    result = vector_store.collection.get(
        ids=["chunk-1", "chunk-2"],
        include=["documents", "metadatas"],
    )

    assert len(result["ids"]) == 2
    assert "Machine learning" in result["documents"]
    assert result["metadatas"][0]["document_id"] == "test-book"


def test_upsert_updates_existing_chunk(vector_store):
    """Verify upsert updates existing IDs instead of duplicating them."""

    first_chunk = make_chunk("chunk-1", "Original text")

    vector_store.add_embeddings(
        [first_chunk],
        [[0.1, 0.2]],
    )

    updated_chunk = make_chunk("chunk-1", "Updated text")

    vector_store.add_embeddings(
        [updated_chunk],
        [[0.3, 0.4]],
    )

    assert vector_store.count() == 1

    result = vector_store.collection.get(
        ids=["chunk-1"],
        include=["documents"],
    )

    assert result["documents"] == ["Updated text"]


def test_mismatched_chunks_and_embeddings_raise_error(vector_store):
    """Verify chunk and embedding counts must match."""

    chunks = [
        make_chunk("chunk-1", "Some text"),
    ]

    with pytest.raises(ValueError, match="must match"):
        vector_store.add_embeddings(chunks, [])


def test_duplicate_chunk_ids_raise_error(vector_store):
    """Verify duplicate chunk IDs are rejected."""

    chunks = [
        make_chunk("chunk-1", "First text"),
        make_chunk("chunk-1", "Second text"),
    ]

    embeddings = [
        [0.1, 0.2],
        [0.3, 0.4],
    ]

    with pytest.raises(ValueError, match="unique"):
        vector_store.add_embeddings(chunks, embeddings)


def test_empty_input_returns_zero(vector_store):
    """Verify empty input does not write anything."""

    result = vector_store.add_embeddings([], [])

    assert result == 0
    assert vector_store.count() == 0


@pytest.mark.parametrize(
    "batch_size",
    [0, -1, 101, 1.5, True, False],
)
def test_invalid_batch_size_raises_error(vector_store, batch_size):
    """Verify that invalid batch sizes are rejected."""

    with pytest.raises(ValueError, match="batch_size"):
        vector_store.add_embeddings(
            [make_chunk("chunk-1", "Some text")],
            [[0.1, 0.2]],
            batch_size=batch_size,
        )

def test_search_by_embedding_returns_similar_chunks(vector_store):
    """Verify that search returns the closest chunks first."""

    chunks = [
        make_chunk("chunk-1", "Machine learning"),
        make_chunk("chunk-2", "Neural networks"),
        make_chunk("chunk-3", "Deep learning"),
    ]

    embeddings = [
        [1.0, 0.0],
        [0.0, 1.0],
        [0.8, 0.2],
    ]

    vector_store.add_embeddings(chunks, embeddings)

    results = vector_store.search_by_embedding(
        [1.0, 0.0],
        k=2,
    )

    assert len(results) == 2
    assert results[0][0].page_content == "Machine learning"
    assert results[0][1] < results[1][1]


def test_search_with_metadata_filter(vector_store):
    """Verify that metadata filters restrict search results."""

    chunks = [
        Document(
            page_content="Machine learning",
            metadata={
                "chunk_id": "chunk-1",
                "document_id": "book-1",
            },
        ),
        Document(
            page_content="Neural networks",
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

    results = vector_store.search_by_embedding(
        [1.0, 0.0],
        where={"document_id": "book-2"},
    )

    assert len(results) == 1
    assert results[0][0].page_content == "Neural networks"


def test_search_empty_collection_returns_empty_list(vector_store):
    """Verify that searching an empty collection returns no results."""

    results = vector_store.search_by_embedding([1.0, 0.0])

    assert results == []


@pytest.mark.parametrize("invalid_k", [0, -1, 1.5, True, False])
def test_search_invalid_k_raises_error(vector_store, invalid_k):
    """Verify that k must be a positive integer."""

    with pytest.raises(ValueError, match="positive integer"):
        vector_store.search_by_embedding([1.0, 0.0], k=invalid_k)


def test_search_empty_embedding_raises_error(vector_store):
    """Verify that empty query embeddings are rejected."""

    with pytest.raises(ValueError, match="non-empty vector"):
        vector_store.search_by_embedding([])
        
        
@pytest.mark.parametrize("invalid_vector", [0.5, "invalid"])
def test_invalid_vector_structure_raises_error(vector_store, invalid_vector):
    """Verify that vectors must be lists or tuples."""

    chunks = [make_chunk("chunk-1", "Machine learning")]

    with pytest.raises(ValueError, match="non-empty vectors"):
        vector_store.add_embeddings(
            chunks,
            [invalid_vector],
        )


def test_empty_vector_raises_error(vector_store):
    """Verify that empty embedding vectors are rejected."""

    chunks = [make_chunk("chunk-1", "Machine learning")]

    with pytest.raises(ValueError, match="non-empty vectors"):
        vector_store.add_embeddings(
            chunks,
            [[]],
        )
        
@pytest.mark.parametrize("invalid_value", ["0.5", None, True])
def test_non_numeric_embeddings_raise_error(vector_store, invalid_value):
    """Verify that non-numeric embedding values are rejected."""

    chunks = [make_chunk("chunk-1", "Machine learning")]
    embeddings = [[0.1, invalid_value, 0.3]]

    with pytest.raises(ValueError, match="non-numeric values"):
        vector_store.add_embeddings(chunks, embeddings)
        
@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_embeddings_raise_error(vector_store, invalid_value):
    """Verify that non-finite embedding values are rejected."""

    chunks = [make_chunk("chunk-1", "Machine learning")]
    embeddings = [[0.1, invalid_value, 0.3]]

    with pytest.raises(ValueError, match="non-finite values"):
        vector_store.add_embeddings(chunks, embeddings)
        
@pytest.mark.parametrize("invalid_value", ["0.5", None, True])
def test_search_non_numeric_embedding_raises_error(vector_store, invalid_value):
    """Verify that non-numeric query embedding values are rejected."""

    query_embedding = [0.1, invalid_value, 0.3]

    with pytest.raises(ValueError, match="non-numeric values"):
        vector_store.search_by_embedding(query_embedding)
        
@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), float("-inf")])
def test_search_non_finite_embedding_raises_error(vector_store, invalid_value):
    """Verify that non-finite query embedding values are rejected."""

    with pytest.raises(ValueError, match="non-finite values"):
        vector_store.search_by_embedding([0.1, invalid_value, 0.3])
        
def test_data_persists_after_reinitialization(tmp_path):
    """Verify that stored data survives vector store reinitialization."""

    persist_directory = tmp_path / "chroma_db"

    first_store = ChromaVectorStore(
        persist_directory=persist_directory
    )

    chunks = [make_chunk("chunk-1", "Machine learning")]
    embeddings = [[0.1, 0.2, 0.3]]

    first_store.add_embeddings(chunks, embeddings)

    second_store = ChromaVectorStore(
        persist_directory=persist_directory
    )

    assert second_store.count() == 1

    results = second_store.search_by_embedding(
        [0.1, 0.2, 0.3],
        k=1,
    )

    assert len(results) == 1
    assert results[0][0].page_content == "Machine learning"
    
    
def test_retry_after_partial_failure_is_idempotent(vector_store, monkeypatch):
    """Verify retry safely recovers after a partial batch failure."""

    chunks = [
        make_chunk(f"chunk-{i}", f"Text {i}")
        for i in range(3)
    ]
    embeddings = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]

    original_upsert = vector_store.collection.upsert
    calls = 0

    def failing_upsert(**kwargs):
        """Simulate a failure during the second batch."""

        nonlocal calls
        calls += 1

        if calls == 2:
            raise RuntimeError("Simulated batch failure")

        return original_upsert(**kwargs)

    monkeypatch.setattr(vector_store.collection, "upsert", failing_upsert)

    with pytest.raises(RuntimeError, match="Simulated batch failure"):
        vector_store.add_embeddings(chunks, embeddings, batch_size=2)

    assert vector_store.count() == 2

    monkeypatch.setattr(vector_store.collection, "upsert", original_upsert)

    stored_count = vector_store.add_embeddings(
        chunks,
        embeddings,
        batch_size=2,
    )

    assert stored_count == 3
    assert vector_store.count() == 3
    
def test_search_inconsistent_result_lengths_raise_error(vector_store, monkeypatch):
    """Verify inconsistent query result lengths are rejected."""

    fake_results = {
        "documents": [["Text"]],
        "metadatas": [[{"chunk_id": "chunk-1"}]],
        "distances": [[0.1, 0.2]],
    }

    monkeypatch.setattr(
        vector_store.collection,
        "query",
        lambda **kwargs: fake_results,
    )

    monkeypatch.setattr(vector_store, "count", lambda: 1)

    with pytest.raises(RuntimeError, match="Inconsistent"):
        vector_store.search_by_embedding([0.1, 0.2])
        
def test_search_invalid_metadata_raises_error(vector_store, monkeypatch):
    """Verify invalid metadata in query results is rejected."""

    fake_results = {
        "documents": [["Text"]],
        "metadatas": [[None]],
        "distances": [[0.1]],
    }

    monkeypatch.setattr(
        vector_store.collection,
        "query",
        lambda **kwargs: fake_results,
    )

    monkeypatch.setattr(vector_store, "count", lambda: 1)

    with pytest.raises(RuntimeError, match="Invalid metadata"):
        vector_store.search_by_embedding([0.1, 0.2])
        
def test_search_non_finite_distance_raises_error(vector_store, monkeypatch):
    """Verify non-finite distances in query results are rejected."""

    fake_results = {
        "documents": [["Text"]],
        "metadatas": [[{"chunk_id": "chunk-1"}]],
        "distances": [[float("nan")]],
    }

    monkeypatch.setattr(
        vector_store.collection,
        "query",
        lambda **kwargs: fake_results,
    )

    monkeypatch.setattr(vector_store, "count", lambda: 1)

    with pytest.raises(RuntimeError, match="Invalid distance"):
        vector_store.search_by_embedding([0.1, 0.2])