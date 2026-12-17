
import pytest
from dataclasses import FrozenInstanceError

from src.application.dto import Source, ChatResponse


def test_source_supports_page_and_section():
    """Create sources for books and documentation."""

    book_source = Source(
        document_id="book_1",
        source="books/ml.pdf",
        passage="Machine learning content.",
        page=10,
    )

    documentation_source = Source(
        document_id="docs_1",
        source="documentation",
        passage="Supervised learning content.",
        section="Supervised Learning",
    )

    assert book_source.page == 10
    assert book_source.section is None

    assert documentation_source.page is None
    assert documentation_source.section == "Supervised Learning"


def test_source_is_immutable():
    """Prevent modifying a source after creation."""

    source = Source(
        document_id="book_1",
        source="books/ml.pdf",
        passage="Machine learning content.",
        page=10,
    )

    with pytest.raises(FrozenInstanceError):
        source.page = 20


def test_chat_response_is_immutable():
    """Prevent modifying a chat response after creation."""

    response = ChatResponse(
        answer="Test answer",
        sources=[],
    )

    with pytest.raises(FrozenInstanceError):
        response.answer = "Modified answer"
