
import pytest

from unittest.mock import Mock

from langchain_core.documents import Document

from src.retrieval.reranker import CrossEncoderReranker


@pytest.fixture
def reranker():
    """Create a reranker with a mocked cross-encoder."""

    instance = CrossEncoderReranker.__new__(CrossEncoderReranker)
    instance.model = Mock()

    return instance


def test_rerank_sorts_documents_by_score(reranker):
    """Verify that documents are sorted by descending relevance."""

    documents = [
        Document(page_content="First document"),
        Document(page_content="Second document"),
        Document(page_content="Third document"),
    ]

    reranker.model.predict.return_value = [0.3, 0.9, 0.6]

    results = reranker.rerank(
        "Test query",
        documents,
    )

    assert [item[0].page_content for item in results] == [
        "Second document",
        "Third document",
        "First document",
    ]

    assert [item[1] for item in results] == [0.9, 0.6, 0.3]


def test_rerank_returns_only_top_n(reranker):
    """Verify that only the requested number of results is returned."""

    documents = [
        Document(page_content="First document"),
        Document(page_content="Second document"),
        Document(page_content="Third document"),
    ]

    reranker.model.predict.return_value = [0.3, 0.9, 0.6]

    results = reranker.rerank(
        "Test query",
        documents,
        top_n=2,
    )

    assert len(results) == 2
    assert results[0][0].page_content == "Second document"


def test_rerank_empty_documents_returns_empty_list(reranker):
    """Verify that empty document lists return no results."""

    results = reranker.rerank("Test query", [])

    assert results == []
    reranker.model.predict.assert_not_called()


def test_rerank_empty_query_raises_error(reranker):
    """Verify that empty queries are rejected."""

    with pytest.raises(ValueError, match="cannot be empty"):
        reranker.rerank("   ", [])


def test_rerank_invalid_top_n_raises_error(reranker):
    """Verify that top_n must be a positive integer."""

    with pytest.raises(ValueError, match="positive integer"):
        reranker.rerank(
            "Test query",
            [],
            top_n=0,
        )


def test_rerank_invalid_documents_raise_error(reranker):
    """Verify that documents must contain valid text."""

    documents = [
        Document(page_content="Valid document"),
        Document(page_content="   "),
    ]

    with pytest.raises(ValueError, match="valid text"):
        reranker.rerank("Test query", documents)

def test_rerank_passes_query_document_pairs(reranker):
    """Verify that query-document pairs are passed to the model."""

    documents = [
        Document(page_content="First document"),
        Document(page_content="Second document"),
    ]

    reranker.model.predict.return_value = [0.8, 0.5]

    reranker.rerank("Test query", documents)

    reranker.model.predict.assert_called_once_with([
        ("Test query", "First document"),
        ("Test query", "Second document"),
    ])
    
def test_rerank_mismatched_scores_raise_error(reranker):
    """Verify that mismatched score counts are rejected."""

    documents = [
        Document(page_content="First document"),
        Document(page_content="Second document"),
    ]

    reranker.model.predict.return_value = [0.8]

    with pytest.raises(RuntimeError, match="does not match"):
        reranker.rerank("Test query", documents)
        
@pytest.mark.parametrize(
    "invalid_score",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        "0.5",
        True,
        None,
    ],
)
def test_rerank_invalid_scores_raise_error(reranker, invalid_score):
    """Verify that invalid relevance scores are rejected."""

    documents = [Document(page_content="Test document")]

    reranker.model.predict.return_value = [invalid_score]

    with pytest.raises(RuntimeError, match="invalid relevance score"):
        reranker.rerank("Test query", documents)
        
@pytest.mark.parametrize("invalid_top_n", [-1, 1.5, True, False])
def test_rerank_invalid_top_n_values_raise_error(reranker, invalid_top_n):
    """Verify that invalid top_n values are rejected."""

    with pytest.raises(ValueError, match="positive integer"):
        reranker.rerank(
            "Test query",
            [],
            top_n=invalid_top_n,
        )

def test_init_caps_sequence_length(monkeypatch):
    """Limit the cross-encoder input length to keep reranking fast."""

    factory = Mock()
    monkeypatch.setattr("src.retrieval.reranker.CrossEncoder", factory)

    CrossEncoderReranker("test-model", device="cpu")

    factory.assert_called_once_with(
        "test-model",
        device="cpu",
        max_length=512,
    )

def test_init_accepts_custom_max_length(monkeypatch):
    """Allow configuring the cross-encoder maximum sequence length."""

    factory = Mock()
    monkeypatch.setattr(
        "src.retrieval.reranker.CrossEncoder",
        factory,
    )

    CrossEncoderReranker(
        "test-model",
        device="cpu",
        max_length=256,
    )

    factory.assert_called_once_with(
        "test-model",
        device="cpu",
        max_length=256,
    )
    
def test_rerank_invalid_documents_does_not_call_model(reranker):
    """Skip model prediction when document validation fails."""

    documents = [
        Document(page_content="Valid document"),
        Document(page_content="   "),
    ]

    with pytest.raises(ValueError, match="valid text"):
        reranker.rerank("Test query", documents)

    reranker.model.predict.assert_not_called()