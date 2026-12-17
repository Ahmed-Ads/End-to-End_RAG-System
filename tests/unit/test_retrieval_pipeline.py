
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from src.retrieval.retriever import Retriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.retrieval_pipeline import RetrievalPipeline

from src.retrieval.exceptions import RetrievalError

@pytest.fixture
def pipeline():
    """Create a pipeline with mocked retrieval components."""

    retriever = Mock(spec=Retriever)
    reranker = Mock(spec=CrossEncoderReranker)

    return RetrievalPipeline(
        retriever=retriever,
        reranker=reranker,
    )

def test_pipeline_rejects_invalid_retriever():
    """Verify that invalid retrievers are rejected."""

    with pytest.raises(TypeError, match="retriever"):
        RetrievalPipeline(
            retriever=None,
            reranker=Mock(spec=CrossEncoderReranker),
        )


def test_pipeline_rejects_invalid_reranker():
    """Verify that invalid rerankers are rejected."""

    with pytest.raises(TypeError, match="reranker"):
        RetrievalPipeline(
            retriever=Mock(spec=Retriever),
            reranker=None,
        )

def test_pipeline_retrieves_and_reranks_documents(pipeline):
    """Verify that retrieved candidates are passed to the reranker."""

    documents = [
        Document(page_content="First document"),
        Document(page_content="Second document"),
        Document(page_content="Third document"),
    ]

    pipeline.retriever.retrieve.return_value = [
        (documents[0], 0.12),
        (documents[1], 0.18),
        (documents[2], 0.25),
    ]

    expected_results = [
        (documents[1], 0.95),
        (documents[0], 0.87),
    ]

    pipeline.reranker.rerank.return_value = expected_results

    results = pipeline.retrieve(
        "Test query",
        candidate_k=20,
        top_n=2,
        where={"track": "machine_learning"},
    )

    pipeline.retriever.retrieve.assert_called_once_with(
        query="Test query",
        k=20,
        where={"track": "machine_learning"},
    )

    pipeline.reranker.rerank.assert_called_once_with(
        query="Test query",
        documents=documents,
        top_n=2,
    )

    assert results == expected_results


def test_pipeline_returns_empty_when_no_candidates_exist(pipeline):
    """Verify that reranking is skipped when retrieval returns no candidates."""

    pipeline.retriever.retrieve.return_value = []

    results = pipeline.retrieve("Test query")

    assert results == []
    pipeline.reranker.rerank.assert_not_called()


@pytest.mark.parametrize("candidate_k", [0, -1, True, 1.5])
def test_pipeline_rejects_invalid_candidate_k(pipeline, candidate_k):
    """Verify that candidate_k must be a positive integer."""

    with pytest.raises(ValueError, match="candidate_k"):
        pipeline.retrieve(
            "Test query",
            candidate_k=candidate_k,
        )


@pytest.mark.parametrize("top_n", [0, -1, True, 1.5])
def test_pipeline_rejects_invalid_top_n(pipeline, top_n):
    """Verify that top_n must be a positive integer."""

    with pytest.raises(ValueError, match="top_n"):
        pipeline.retrieve(
            "Test query",
            top_n=top_n,
        )


def test_pipeline_rejects_top_n_greater_than_candidate_k(pipeline):
    """Verify that top_n cannot exceed the candidate retrieval limit."""

    with pytest.raises(ValueError, match="greater than candidate_k"):
        pipeline.retrieve(
            "Test query",
            candidate_k=5,
            top_n=10,
        )


def test_pipeline_wraps_retriever_errors(pipeline):
    """Wrap retriever failures and preserve the original error."""

    original_error = RuntimeError("Vector store unavailable")
    pipeline.retriever.retrieve.side_effect = original_error

    with pytest.raises(RetrievalError) as exc_info:
        pipeline.retrieve("Test query")

    assert exc_info.value.__cause__ is original_error
    pipeline.reranker.rerank.assert_not_called()


def test_pipeline_wraps_reranker_errors(pipeline):
    """Wrap reranker failures and preserve the original error."""

    pipeline.retriever.retrieve.return_value = [
        (Document(page_content="Test document"), 0.9)
    ]

    original_error = RuntimeError("Reranker inference failed")
    pipeline.reranker.rerank.side_effect = original_error

    with pytest.raises(RetrievalError) as exc_info:
        pipeline.retrieve("Test query")

    assert exc_info.value.__cause__ is original_error

def test_retrieve_uses_ten_candidates_by_default():
    """Fetch ten candidates by default to keep reranking fast."""
    
    retriever = Mock(spec=Retriever)
    reranker = Mock(spec=CrossEncoderReranker)
    retriever.retrieve.return_value = [(Document(page_content="text"), 0.1)]
    reranker.rerank.return_value = []

    RetrievalPipeline(retriever, reranker).retrieve("query")

    assert retriever.retrieve.call_args.kwargs["k"] == 10


@pytest.mark.parametrize("query", ["", "   "])
def test_pipeline_rejects_empty_query(pipeline, query):
    """Reject empty queries before calling retrieval components."""

    with pytest.raises(ValueError, match="query"):
        pipeline.retrieve(query)

    pipeline.retriever.retrieve.assert_not_called()
    pipeline.reranker.rerank.assert_not_called()
    
@pytest.mark.parametrize("query", ["", "   "])
def test_pipeline_rejects_empty_query(pipeline, query):
    """Reject empty queries before calling pipeline components."""

    with pytest.raises(ValueError, match="(?i)query"):
        pipeline.retrieve(query)

    pipeline.retriever.retrieve.assert_not_called()
    pipeline.reranker.rerank.assert_not_called()