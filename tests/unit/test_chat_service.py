from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from src.application.chat_service import ChatService
from src.application.dto import ChatResponse, Source
from src.application.exceptions import ChatServiceError
from src.generation.dto import GenerationEvidence, GenerationResult
from src.generation.exceptions import GenerationError
from src.generation.generator import GeminiGenerator
from src.retrieval.exceptions import RetrievalError
from src.retrieval.retrieval_pipeline import RetrievalPipeline
def test_chat_returns_answer_and_sources():
    """Verify chat orchestrates retrieval and generation correctly."""

    # Arrange
    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    document = Document(
        page_content="Machine learning enables systems to learn from data.",
        metadata={
            "document_id": "ml-book",
            "page": 4,
            "source": "machine_learning.pdf",
        },
    )

    retrieval_pipeline.retrieve.return_value = [
        (document, 0.95)
    ]

    generator.generate.return_value = GenerationResult(
        answer="Machine learning learns from data.",
        context_documents=[document],
    )

    chat_service = ChatService(
        retrieval_pipeline=retrieval_pipeline,
        generator=generator,
    )

    # Act
    result = chat_service.chat("What is machine learning?")

    # Assert
    assert isinstance(result, ChatResponse)
    assert result.answer == "Machine learning learns from data."
    assert result.sources == [
        Source(
            document_id="ml-book",
            page=5,
            passage="Machine learning enables systems to learn from data.",
            source="machine_learning.pdf",
        )
    ]
    

def test_chat_calls_dependencies_with_correct_arguments():
    """Verify retrieval and generation receive the expected arguments."""

    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    document = Document(
        page_content="Machine learning enables systems to learn from data.",
        metadata={
            "document_id": "ml-book",
            "page": 4,
            "source": "machine_learning.pdf",
        },
    )

    retrieval_pipeline.retrieve.return_value = [(document, 0.95)]

    generator.generate.return_value = GenerationResult(
        answer="Machine learning learns from data.",
        context_documents=[document],
    )

    chat_service = ChatService(retrieval_pipeline, generator)

    query = "What is machine learning?"
    chat_service.chat(query)

    retrieval_pipeline.retrieve.assert_called_once_with(query=query)

    generator.generate.assert_called_once_with(
        query=query,
        documents=[document],
    )


def test_chat_returns_empty_sources_when_no_context_documents():
    """Verify chat returns an empty source list when no documents were used."""

    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    retrieval_pipeline.retrieve.return_value = []

    generator.generate.return_value = GenerationResult(
        answer="I don't have enough information to answer this question.",
        context_documents=[],
    )

    chat_service = ChatService(retrieval_pipeline, generator)

    result = chat_service.chat("Unknown question")

    assert result.answer == (
        "I don't have enough information to answer this question."
    )
    assert result.sources == []


def test_chat_uses_only_context_documents_as_sources():
    """Verify sources only include documents used during generation."""

    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    retrieved_document = Document(
        page_content="Retrieved content.",
        metadata={
            "document_id": "doc-1",
            "page": 0,
            "source": "book.pdf",
        },
    )

    unused_document = Document(
        page_content="Unused content.",
        metadata={
            "document_id": "doc-2",
            "page": 9,
            "source": "another_book.pdf",
        },
    )

    retrieval_pipeline.retrieve.return_value = [
        (retrieved_document, 0.95),
        (unused_document, 0.85),
    ]

    generator.generate.return_value = GenerationResult(
        answer="Generated answer.",
        context_documents=[retrieved_document],
    )

    chat_service = ChatService(retrieval_pipeline, generator)

    result = chat_service.chat("Test query")

    assert len(result.sources) == 1
    assert result.sources == [
        Source(
            document_id="doc-1",
            page=1,
            passage="Retrieved content.",
            source="book.pdf",
        )
    ]


def test_chat_logs_performance_report(caplog):
    """Log a performance report after a chat request."""

    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    retrieval_pipeline.retrieve.return_value = []

    generator.generate.return_value = GenerationResult(
        answer="Test answer",
        context_documents=[],
    )

    chat_service = ChatService(retrieval_pipeline, generator)

    with caplog.at_level("INFO"):
        chat_service.chat("Test query")

    assert "RAG REQUEST PERFORMANCE" in caplog.text
    assert "retrieval" in caplog.text
    assert "generation" in caplog.text


@pytest.mark.parametrize("error", [ValueError("bad prompt"), RuntimeError("bad response")])
def test_chat_wraps_unexpected_generator_errors(error):
    """Convert unexpected generator failures into ChatServiceError."""

    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    retrieval_pipeline.retrieve.return_value = []
    generator.generate.side_effect = error

    chat_service = ChatService(retrieval_pipeline, generator)

    with pytest.raises(ChatServiceError):
        chat_service.chat("Test query")


@pytest.mark.parametrize("query", [None, 123, [], {}])
def test_chat_rejects_non_string_query(query):
    """Reject queries that are not strings."""

    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    chat_service = ChatService(retrieval_pipeline, generator)

    with pytest.raises(TypeError, match="Query must be a string"):
        chat_service.chat(query)

    retrieval_pipeline.retrieve.assert_not_called()
    generator.generate.assert_not_called()


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_chat_rejects_empty_query(query):
    """Reject empty or whitespace-only queries."""

    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    chat_service = ChatService(retrieval_pipeline, generator)

    with pytest.raises(ValueError, match="Query cannot be empty"):
        chat_service.chat(query)

    retrieval_pipeline.retrieve.assert_not_called()
    generator.generate.assert_not_called()


def test_chat_returns_documentation_section_as_source():
    """Verify documentation sources include their section without a page."""

    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    document = Document(
        page_content="Supervised learning uses labeled data.",
        metadata={
            "document_id": "sklearn-guide",
            "section": "Supervised Learning",
            "source": "scikit-learn documentation",
        },
    )

    retrieval_pipeline.retrieve.return_value = [(document, 0.95)]

    generator.generate.return_value = GenerationResult(
        answer="Supervised learning uses labeled data.",
        context_documents=[document],
    )

    chat_service = ChatService(retrieval_pipeline, generator)

    result = chat_service.chat("What is supervised learning?")

    assert result.sources == [
        Source(
            document_id="sklearn-guide",
            source="scikit-learn documentation",
            passage="Supervised learning uses labeled data.",
            section="Supervised Learning",
        )
    ]


@pytest.mark.parametrize(
    "metadata, error_message",
    [
        (
            {"source": "book.pdf"},
            "valid document_id",
        ),
        (
            {"document_id": "book_1"},
            "valid source",
        ),
        (
            {"document_id": "", "source": "book.pdf"},
            "valid document_id",
        ),
        (
            {"document_id": "book_1", "source": "  "},
            "valid source",
        ),
    ],
)
def test_chat_rejects_missing_or_invalid_required_metadata(
    metadata,
    error_message,
):
    """Reject documents with missing or invalid required metadata."""

    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    document = Document(
        page_content="Test content",
        metadata=metadata,
    )

    retrieval_pipeline.retrieve.return_value = [(document, 0.95)]
    generator.generate.return_value = GenerationResult(
        answer="Test answer",
        context_documents=[document],
    )

    chat_service = ChatService(retrieval_pipeline, generator)

    with pytest.raises(ChatServiceError) as exc_info:
        chat_service.chat("Test query")

    assert error_message in str(exc_info.value.__cause__)


@pytest.mark.parametrize("page", [-1, "5", True, 1.5])
def test_chat_rejects_invalid_page_metadata(page):
    """Reject invalid page metadata values."""

    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    document = Document(
        page_content="Test content",
        metadata={
            "document_id": "book_1",
            "source": "book.pdf",
            "page": page,
        },
    )

    retrieval_pipeline.retrieve.return_value = [(document, 0.95)]
    generator.generate.return_value = GenerationResult(
        answer="Test answer",
        context_documents=[document],
    )

    chat_service = ChatService(retrieval_pipeline, generator)

    with pytest.raises(ChatServiceError) as exc_info:
        chat_service.chat("Test query")

    assert "page must be a non-negative integer" in str(exc_info.value.__cause__)


@pytest.mark.parametrize("section", ["", "   ", 123])
def test_chat_rejects_invalid_section_metadata(section):
    """Reject invalid section metadata values."""

    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    document = Document(
        page_content="Test content",
        metadata={
            "document_id": "docs_1",
            "source": "documentation",
            "section": section,
        },
    )

    retrieval_pipeline.retrieve.return_value = [(document, 0.95)]
    generator.generate.return_value = GenerationResult(
        answer="Test answer",
        context_documents=[document],
    )

    chat_service = ChatService(retrieval_pipeline, generator)

    with pytest.raises(ChatServiceError) as exc_info:
        chat_service.chat("Test query")

    assert "section must be a non-empty string" in str(exc_info.value.__cause__)


def test_chat_accepts_source_without_page_or_section():
    """Accept a source that has no page or section locator."""

    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    document = Document(
        page_content="General source content",
        metadata={
            "document_id": "source_1",
            "source": "general_source.txt",
        },
    )

    retrieval_pipeline.retrieve.return_value = [(document, 0.95)]
    generator.generate.return_value = GenerationResult(
        answer="Test answer",
        context_documents=[document],
    )

    chat_service = ChatService(retrieval_pipeline, generator)

    result = chat_service.chat("Test query")

    assert result.sources == [
        Source(
            document_id="source_1",
            source="general_source.txt",
            passage="General source content",
        )
    ]


@pytest.mark.parametrize(
    "retrieval_pipeline, generator, error_message",
    [
        (
            None,
            Mock(spec=GeminiGenerator),
            "retrieval_pipeline must be a RetrievalPipeline",
        ),
        (
            Mock(spec=RetrievalPipeline),
            None,
            "generator must be a GeminiGenerator",
        ),
    ],
)
def test_chat_service_rejects_invalid_dependencies(
    retrieval_pipeline,
    generator,
    error_message,
):
    """Reject dependencies that do not match the required types."""

    with pytest.raises(TypeError, match=error_message):
        ChatService(retrieval_pipeline, generator)


def test_chat_preserves_all_context_chunks_in_order():
    """Preserve every context chunk, including chunks from the same page."""

    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    documents = [
        Document(
            page_content="Page 1 chunk 1",
            metadata={
                "document_id": "book-1",
                "source": "book.pdf",
                "page": 0,
            },
        ),
        Document(
            page_content="Page 2",
            metadata={
                "document_id": "book-1",
                "source": "book.pdf",
                "page": 1,
            },
        ),
        Document(
            page_content="Page 1 chunk 2",
            metadata={
                "document_id": "book-1",
                "source": "book.pdf",
                "page": 0,
            },
        ),
    ]

    retrieval_pipeline.retrieve.return_value = [
        (document, 0.9) for document in documents
    ]

    generator.generate.return_value = GenerationResult(
        answer="Answer [Source 1] [Source 3]",
        context_documents=documents,
    )

    service = ChatService(retrieval_pipeline, generator)

    response = service.chat("What is ML?")

    assert len(response.sources) == 3
    assert [source.page for source in response.sources] == [1, 2, 1]
    assert [source.passage for source in response.sources] == [
        "Page 1 chunk 1",
        "Page 2",
        "Page 1 chunk 2",
    ]

def test_chat_ignores_evidence_for_unknown_source_index():
    """Ignore evidence that references a nonexistent source."""

    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    document = Document(
        page_content="Actual source passage.",
        metadata={
            "document_id": "book-1",
            "source": "book.pdf",
            "page": 0,
        },
    )

    retrieval_pipeline.retrieve.return_value = [(document, 0.9)]

    generator.generate.return_value = GenerationResult(
        answer="Generated answer",
        context_documents=[document],
        evidence=[
            GenerationEvidence(
                source_index=2,
                quote="Some quotation",
            )
        ],
    )

    service = ChatService(retrieval_pipeline, generator)

    response = service.chat("Test query")

    assert len(response.sources) == 1
    assert response.sources[0].quote is None

def test_chat_maps_evidence_to_correct_context_documents():
    """Attach each quotation to its matching context document."""

    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    documents = [
        Document(
            page_content="First passage contains the first quotation.",
            metadata={
                "document_id": "book-1",
                "source": "book.pdf",
                "page": 0,
            },
        ),
        Document(
            page_content="Second passage contains another quotation.",
            metadata={
                "document_id": "book-1",
                "source": "book.pdf",
                "page": 0,
            },
        ),
    ]

    retrieval_pipeline.retrieve.return_value = [
        (document, 0.9) for document in documents
    ]

    generator.generate.return_value = GenerationResult(
        answer="Answer [Source 1] [Source 2]",
        context_documents=documents,
        evidence=[
            GenerationEvidence(
                source_index=2,
                quote="another quotation",
            ),
            GenerationEvidence(
                source_index=1,
                quote="first quotation",
            ),
        ],
    )

    service = ChatService(retrieval_pipeline, generator)

    response = service.chat("What is ML?")

    assert len(response.sources) == 2

    assert response.sources[0].quote == "first quotation"
    assert response.sources[0].passage == documents[0].page_content

    assert response.sources[1].quote == "another quotation"
    assert response.sources[1].passage == documents[1].page_content

def test_chat_rejects_quote_not_found_in_passage():
    """Reject evidence quotations that do not match their source passage."""

    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    document = Document(
        page_content="Actual source passage.",
        metadata={
            "document_id": "book-1",
            "source": "book.pdf",
            "page": 0,
        },
    )

    retrieval_pipeline.retrieve.return_value = [(document, 0.9)]

    generator.generate.return_value = GenerationResult(
        answer="Generated answer",
        context_documents=[document],
        evidence=[
            GenerationEvidence(
                source_index=1,
                quote="Incorrect quotation",
            )
        ],
    )

    service = ChatService(retrieval_pipeline, generator)

    with pytest.raises(ChatServiceError) as exc_info:
        service.chat("Test query")

    assert "Quote must exist" in str(exc_info.value.__cause__)



def test_chat_keeps_different_section_sources():
    """Keep sources that refer to different sections."""
    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    documents = [
        Document(
            page_content="Section 1",
            metadata={
                "document_id": "docs-1",
                "source": "guide.md",
                "section": "Introduction",
            },
        ),
        Document(
            page_content="Section 2",
            metadata={
                "document_id": "docs-1",
                "source": "guide.md",
                "section": "Installation",
            },
        ),
    ]

    retrieval_pipeline.retrieve.return_value = [
        (document, 0.9) for document in documents
    ]
    generator.generate.return_value = GenerationResult(
        answer="Answer",
        context_documents=documents,
    )

    service = ChatService(retrieval_pipeline, generator)

    response = service.chat("How to install?")

    assert [source.section for source in response.sources] == [
        "Introduction",
        "Installation",
    ]
    
def test_chat_wraps_retrieval_errors():
    """Wrap retrieval failures and preserve the original error chain."""

    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    original_error = RuntimeError("Vector store unavailable")
    retrieval_error = RetrievalError("Retrieval failed")
    retrieval_error.__cause__ = original_error

    retrieval_pipeline.retrieve.side_effect = retrieval_error

    chat_service = ChatService(retrieval_pipeline, generator)

    with pytest.raises(ChatServiceError) as exc_info:
        chat_service.chat("Test query")

    assert isinstance(exc_info.value.__cause__, RetrievalError)
    assert exc_info.value.__cause__.__cause__ is original_error
    generator.generate.assert_not_called()


def test_chat_wraps_generation_errors():
    """Wrap generation failures and preserve the original error chain."""

    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    generator = Mock(spec=GeminiGenerator)

    retrieval_pipeline.retrieve.return_value = []

    original_error = RuntimeError("Gemini unavailable")
    generation_error = GenerationError("Generation failed")
    generation_error.__cause__ = original_error

    generator.generate.side_effect = generation_error

    chat_service = ChatService(retrieval_pipeline, generator)

    with pytest.raises(ChatServiceError) as exc_info:
        chat_service.chat("Test query")

    assert isinstance(exc_info.value.__cause__, GenerationError)
    assert exc_info.value.__cause__.__cause__ is original_error