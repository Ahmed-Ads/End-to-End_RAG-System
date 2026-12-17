import pytest
from pydantic import ValidationError

from src.api.schemas.chat import ChatRequest, SourceSchema, ChatResponse

def test_chat_request_accepts_valid_query():
    """Accept a valid chat query."""
    request = ChatRequest(query="What is machine learning?")

    assert request.query == "What is machine learning?"


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_chat_request_rejects_empty_or_whitespace_query(query):
    """Reject empty or whitespace-only queries."""
    with pytest.raises(ValidationError):
        ChatRequest(query=query)

def test_chat_request_accepts_query_at_max_length():
    """Accept a query containing exactly 4000 characters."""
    request = ChatRequest(query="a" * 4000)

    assert len(request.query) == 4000


def test_chat_request_rejects_query_above_max_length():
    """Reject a query exceeding 4000 characters."""
    with pytest.raises(ValidationError):
        ChatRequest(query="a" * 4001)

@pytest.mark.parametrize("query", [None, 123, True, []])
def test_chat_request_rejects_non_string_query(query):
    """Reject queries that are not strings."""
    with pytest.raises(ValidationError):
        ChatRequest(query=query)
        
def test_source_schema_accepts_book_source():
    """Accept a source containing a valid page number."""
    source = SourceSchema(
        document_id="book-1",
        source="book.pdf",
        page=10,
        source_index=1,
        passage="Relevant source passage.",
    )

    assert source.page == 10
    assert source.section is None


def test_source_schema_accepts_documentation_source():
    """Accept a source containing a documentation section."""
    source = SourceSchema(
        document_id="docs-1",
        source="guide.md",
        section="Installation",
        source_index=1,
        passage="Relevant source passage.",    
    )

    assert source.section == "Installation"
    assert source.page is None


@pytest.mark.parametrize("page", [0, -1])
def test_source_schema_rejects_invalid_page(page):
    """Reject page numbers below one."""
    with pytest.raises(ValidationError):
        SourceSchema(
            document_id="book-1",
            source="book.pdf",
            page=page,
            source_index=1,
            passage="Relevant source passage.",
        )


def test_source_schema_accepts_source_without_page_or_section():
    """Accept a source without page or section."""
    source = SourceSchema(
        document_id="source-1",
        source="unknown.pdf",
        source_index=1,
        passage="Relevant source passage.",
    )

    assert source.page is None
    assert source.section is None
    
    
def test_chat_response_accepts_valid_response():
    """Accept a response containing an answer and sources."""
    response = ChatResponse(
        answer="Machine learning is a field of AI.",
        sources=[
            SourceSchema(
                document_id="book-1",
                source="book.pdf",
                page=10,
                source_index=1,
                passage="Relevant source passage.",
            ),
            SourceSchema(
                document_id="docs-1",
                source="guide.md",
                section="Introduction",
                source_index=2,
                passage="Another relevant source passage.",
            ),
        ],
    )

    assert response.answer == "Machine learning is a field of AI."
    assert len(response.sources) == 2


def test_chat_response_accepts_empty_sources():
    """Accept a response without source references."""
    response = ChatResponse(
        answer="I don't have enough information.",
        sources=[],
    )

    assert response.sources == []