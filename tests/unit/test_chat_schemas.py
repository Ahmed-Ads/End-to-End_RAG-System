
import pytest
from pydantic import ValidationError

from src.api.schemas.chat import (
    ChatRequest,
    SourceSchema,
    ChatResponse,
)


def test_chat_request_accepts_valid_query():
    """Verify a valid chat request is accepted."""

    request = ChatRequest(query="What is machine learning?")

    assert request.query == "What is machine learning?"


def test_chat_request_rejects_empty_query():
    """Verify an empty query is rejected."""

    with pytest.raises(ValidationError):
        ChatRequest(query="")


def test_chat_request_rejects_invalid_query_type():
    """Verify a non-string query is rejected."""

    with pytest.raises(ValidationError):
        ChatRequest(query=123)


def test_source_schema_accepts_valid_source():
    """Verify a valid source is accepted."""

    source = SourceSchema(
        source_index=1,
        document_id="ml-book",
        source="machine_learning.pdf",
        passage="Machine learning enables systems to learn from data.",
        page=5,
    )

    assert source.document_id == "ml-book"
    assert source.page == 5
    assert source.source == "machine_learning.pdf"
    assert source.passage == "Machine learning enables systems to learn from data."
    assert source.quote is None


@pytest.mark.parametrize("page", [0, -1])
def test_source_schema_rejects_invalid_page(page):
    """Verify source pages must be greater than or equal to one."""

    with pytest.raises(ValidationError):
        SourceSchema(
            document_id="ml-book",
            source="machine_learning.pdf",
            passage="Machine learning content.",    
            page=page,
        )


def test_chat_response_accepts_multiple_sources():
    """Verify a response can contain multiple valid sources."""

    response = ChatResponse(
        answer="Machine learning learns from data.",
        sources=[
            SourceSchema(
                source_index=1,
                document_id="ml-book",
                page=5,
                source="machine_learning.pdf",
                passage="Machine learning content.",
                quote="learning from data",
            ),
            SourceSchema(
                source_index=2,
                document_id="dl-book",
                page=12,
                source="deep_learning.pdf",
                passage="Deep learning content.",
            ),
        ],
    )

    assert len(response.sources) == 2
    assert response.sources[0].document_id == "ml-book"
    assert response.sources[1].document_id == "dl-book"
    assert response.sources[0].quote == "learning from data"
    assert response.sources[1].quote is None
    assert response.sources[0].source_index == 1
    assert response.sources[1].source_index == 2