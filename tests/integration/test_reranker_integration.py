import math

import pytest
from langchain_core.documents import Document

from src.retrieval.reranker import CrossEncoderReranker


@pytest.fixture(scope="module")
def real_reranker():
    """Load the real cross-encoder model once for integration tests."""

    return CrossEncoderReranker()

@pytest.mark.integration
def test_real_reranker_scores_and_ranks_documents(real_reranker):
    """Verify that the real model scores and ranks relevant documents."""

    query = "What causes overfitting in machine learning?"

    documents = [
        Document(
            page_content=(
                "Overfitting happens when a machine learning model "
                "memorizes training data and fails to generalize "
                "to unseen data."
            )
        ),
        Document(
            page_content=(
                "Neural networks consist of interconnected layers "
                "of artificial neurons."
            )
        ),
        Document(
            page_content=(
                "Regularization techniques help prevent overfitting "
                "by discouraging overly complex models."
            )
        ),
    ]

    results = real_reranker.rerank(
        query,
        documents,
        top_n=2,
    )

    assert len(results) == 2

    scores = [score for _, score in results]

    assert all(math.isfinite(score) for score in scores)
    assert scores == sorted(scores, reverse=True)

    assert "overfitting" in results[0][0].page_content.lower()
    assert "memorizes training data" in results[0][0].page_content