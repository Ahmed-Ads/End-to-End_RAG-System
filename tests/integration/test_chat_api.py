from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient

from src.api.main import app
from src.application.dto import ChatResponse as ApplicationChatResponse
from src.application.dto import Source
from src.application.chat_service import ChatService
from src.application.exceptions import ChatServiceError


def configure_application(monkeypatch):
    """Configure mocked dependencies for application lifecycle tests."""

    settings = SimpleNamespace(
        google_api_key="test-key",
        embedding_model="test-embedding",
        generation_model="test-generation",
        reranker_model="test-reranker",
        chroma_persist_directory="test-chroma",
        chroma_collection_name="test-collection",
        max_output_tokens=100,
        max_context_tokens=200,
        max_input_tokens=300,
        model_context_window_tokens=1000,
        safety_margin_tokens=100,
        log_level="INFO"
    )

    monkeypatch.setattr("src.api.main.Settings", lambda: settings)

    monkeypatch.setattr("src.api.main.GeminiEmbeddingModel", Mock())
    monkeypatch.setattr("src.api.main.ChromaVectorStore", Mock())
    monkeypatch.setattr("src.api.main.Retriever", Mock())
    monkeypatch.setattr("src.api.main.CrossEncoderReranker", Mock())
    monkeypatch.setattr("src.api.main.RetrievalPipeline", Mock())
    monkeypatch.setattr("src.api.main.GeminiGenerator", Mock())

    chat_service = Mock(spec=ChatService)

    monkeypatch.setattr(
        "src.api.main.ChatService",
        Mock(return_value=chat_service),
    )

    return chat_service


def test_chat_endpoint_through_application_lifecycle(monkeypatch):
    """Test the chat endpoint through the real application lifecycle."""

    chat_service = configure_application(monkeypatch)

    chat_service.chat.return_value = ApplicationChatResponse(
        answer="RAG combines retrieval and generation.",
        sources=[
            Source(
                document_id="book-1",
                source="machine_learning.pdf",
                passage="RAG combines retrieval and generation.",
                page=10,
                quote="retrieval and generation",
            )
        ],
    )

    with TestClient(app) as client:
        response = client.post(
            "/chat",
            json={"query": "What is RAG?"},
        )

    assert response.status_code == 200

    assert response.json() == {
        "answer": "RAG combines retrieval and generation.",
        "sources": [
            {
                "source_index": 1,
                "document_id": "book-1",
                "source": "machine_learning.pdf",
                "passage": "RAG combines retrieval and generation.",
                "section": None,
                "page": 10,
                "quote": "retrieval and generation",
            }
        ],
    }

    chat_service.chat.assert_called_once_with(query="What is RAG?")


def test_chat_endpoint_returns_503_on_chat_service_error(monkeypatch):
    """Return a safe 503 response when the chat service fails."""

    chat_service = configure_application(monkeypatch)

    chat_service.chat.side_effect = ChatServiceError(
        "Internal retrieval failure"
    )

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/chat",
            json={"query": "What is RAG?"},
        )

    assert response.status_code == 503

    assert response.json() == {
        "detail": "The chat service is temporarily unavailable."
    }

    assert "Internal retrieval failure" not in response.text


def test_chat_endpoint_returns_500_on_unexpected_error(monkeypatch):
    """Return a safe 500 response for unexpected errors."""

    chat_service = configure_application(monkeypatch)

    chat_service.chat.side_effect = RuntimeError(
        "Sensitive internal error"
    )

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/chat",
            json={"query": "What is RAG?"},
        )

    assert response.status_code == 500

    assert response.json() == {
        "detail": "An unexpected server error occurred."
    }

    assert "Sensitive internal error" not in response.text
    
def test_chat_endpoint_rejects_empty_query(monkeypatch):
    """Reject empty queries during request validation."""

    chat_service = configure_application(monkeypatch)

    with TestClient(app) as client:
        response = client.post(
            "/chat",
            json={"query": ""},
        )

    assert response.status_code == 422
    chat_service.chat.assert_not_called()

def test_chat_endpoint_rejects_whitespace_query(monkeypatch):
    """Reject whitespace-only queries during request validation."""

    chat_service = configure_application(monkeypatch)

    with TestClient(app) as client:
        response = client.post(
            "/chat",
            json={"query": "   "},
        )

    assert response.status_code == 422
    chat_service.chat.assert_not_called()

def test_cors_allows_configured_frontend_origin(monkeypatch):
    """Allow preflight requests from the configured frontend origin."""

    configure_application(monkeypatch)

    with TestClient(app) as client:
        response = client.options(
            "/chat",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == (
        "http://localhost:5173"
    )
    assert "POST" in response.headers["access-control-allow-methods"]


def test_cors_allows_loopback_ip_frontend_origin(monkeypatch):
    """Allow preflight requests when the frontend is opened via 127.0.0.1."""

    configure_application(monkeypatch)

    with TestClient(app) as client:
        response = client.options(
            "/chat",
            headers={
                "Origin": "http://127.0.0.1:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == (
        "http://127.0.0.1:5173"
    )


def test_cors_rejects_unconfigured_frontend_origin(monkeypatch):
    """Reject preflight requests from unconfigured frontend origins."""

    configure_application(monkeypatch)

    with TestClient(app) as client:
        response = client.options(
            "/chat",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            },
        )

    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers
    
    
def test_chat_endpoint_rejects_query_above_max_length(monkeypatch):
    """Reject oversized queries before processing them."""
    configure_application(monkeypatch)

    with TestClient(app) as client:
        response = client.post(
            "/chat",
            json={"query": "a" * 4001},
        )

    assert response.status_code == 422