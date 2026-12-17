from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.dependencies import get_chat_service
from src.api.routes.chat import router
from src.application.chat_service import ChatService
from src.application.dto import ChatResponse as ApplicationChatResponse
from src.application.dto import Source


@pytest.fixture
def chat_service():
    """Provide a mocked ChatService."""
    return Mock(spec=ChatService)


@pytest.fixture
def client(chat_service):
    """Provide a test client with an overridden ChatService dependency."""
    app = FastAPI()
    app.include_router(router)

    app.dependency_overrides[get_chat_service] = lambda: chat_service

    yield TestClient(app)

    app.dependency_overrides.clear()


@pytest.mark.parametrize(
    ("source", "expected_source"),
    [
        (
            Source(
                document_id="book-1",
                source="machine_learning.pdf",
                passage="Machine learning content.",
                page=10,
            ),
            {
                "source_index": 1,
                "document_id": "book-1",
                "source": "machine_learning.pdf",
                "passage": "Machine learning content.",
                "page": 10,
                "section": None,
                "quote": None,
            },
        ),
        (
            Source(
                document_id="docs-1",
                passage="Installation instructions.",
                source="guide.md",
                section="Installation",
                quote="Install the required dependencies",
            ),
            {
                "source_index": 1,
                "document_id": "docs-1",
                "source": "guide.md",
                "passage": "Installation instructions.",
                "page": None,
                "section": "Installation",
                "quote": "Install the required dependencies",
            },
        ),
    ],
)
def test_chat_returns_answer_and_correctly_mapped_sources(
    client,
    chat_service,
    source,
    expected_source,
):
    """Return the answer and correctly map book or documentation sources."""
    chat_service.chat.return_value = ApplicationChatResponse(
        answer="This is a generated answer. [Source 1]",
        sources=[source],
    )

    response = client.post(
        "/chat",
        json={"query": "What is machine learning?"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "This is a generated answer. [1]",
        "sources": [expected_source],
    }


def test_chat_assigns_sequential_source_indices(
    client,
    chat_service,
):
    """Assign sequential citation indices to multiple sources."""

    sources = [
        Source(
            document_id="book-1",
            source="machine_learning.pdf",
            passage="Machine learning content.",
            page=10,
        ),
        Source(
            document_id="docs-1",
            source="guide.md",
            passage="Installation instructions.",
            section="Installation",
            quote="Install the required dependencies",
        ),
    ]

    chat_service.chat.return_value = ApplicationChatResponse(
        answer="Machine learning [Source 1] requires proper installation [Source 2].",
        sources=sources,
    )

    response = client.post(
        "/chat",
        json={"query": "Explain machine learning."},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == (
        "Machine learning [1] requires proper installation [2]."
    )

    assert [
        source["source_index"]
        for source in data["sources"]
    ] == [1, 2]


def test_chat_calls_service_with_the_requested_query(client, chat_service):
    """Pass the validated user query to ChatService."""
    chat_service.chat.return_value = ApplicationChatResponse(
        answer="Generated answer.",
        sources=[],
    )

    response = client.post(
        "/chat",
        json={"query": "Explain RAG"},
    )

    assert response.status_code == 200
    chat_service.chat.assert_called_once_with(query="Explain RAG")


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "   "},
        {},
        {"query": 123},
    ],
)
def test_chat_rejects_invalid_requests(client, chat_service, payload):
    """Reject invalid requests before calling ChatService."""
    response = client.post("/chat", json=payload)

    assert response.status_code == 422
    chat_service.chat.assert_not_called()