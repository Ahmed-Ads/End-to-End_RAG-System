import pytest
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient

from src.api.main import app


def test_lifespan_initializes_chat_service(monkeypatch):
    """Initialize and store the chat service during application startup."""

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
        timeout_seconds=20,
        max_retries=2,
        log_level="INFO",
    )

    embedding = Mock()
    vector_store = Mock()
    retriever = Mock()
    reranker = Mock()
    pipeline = Mock()
    generator = Mock()
    chat_service = Mock()

    monkeypatch.setattr("src.api.main.Settings", lambda: settings)
    monkeypatch.setattr("src.api.main.GeminiEmbeddingModel", Mock(return_value=embedding))
    monkeypatch.setattr("src.api.main.ChromaVectorStore", Mock(return_value=vector_store))
    monkeypatch.setattr("src.api.main.Retriever", Mock(return_value=retriever))
    monkeypatch.setattr("src.api.main.CrossEncoderReranker", Mock(return_value=reranker))
    monkeypatch.setattr("src.api.main.RetrievalPipeline", Mock(return_value=pipeline))
    monkeypatch.setattr("src.api.main.GeminiGenerator", Mock(return_value=generator))
    monkeypatch.setattr("src.api.main.ChatService", Mock(return_value=chat_service))

    with TestClient(app):
        assert app.state.chat_service is chat_service


def test_chat_router_is_registered():
    """Register the chat router with the FastAPI application."""

    schema = app.openapi()

    assert "/chat" in schema["paths"]
    assert "post" in schema["paths"]["/chat"]
    
    
def test_lifespan_fails_when_reranker_initialization_fails(monkeypatch):
    """Prevent application startup when reranker initialization fails."""

    settings = SimpleNamespace(
        google_api_key="test-key",
        embedding_model="test-embedding",
        chroma_persist_directory="test-chroma",
        chroma_collection_name="test-collection",
        reranker_model="test-reranker",
        timeout_seconds=20,
        max_retries=2,
        log_level="INFO",
    )

    monkeypatch.setattr("src.api.main.Settings", lambda: settings)
    monkeypatch.setattr("src.api.main.GeminiEmbeddingModel", Mock())
    monkeypatch.setattr("src.api.main.ChromaVectorStore", Mock())
    monkeypatch.setattr("src.api.main.Retriever", Mock())

    monkeypatch.setattr(
        "src.api.main.CrossEncoderReranker",
        Mock(side_effect=RuntimeError("Reranker initialization failed")),
    )

    if hasattr(app.state, "chat_service"):
        delattr(app.state, "chat_service")

    with pytest.raises(
        RuntimeError,
        match="Reranker initialization failed",
    ):
        with TestClient(app):
            pass

    assert not hasattr(app.state, "chat_service")
    

def test_lifespan_passes_generation_settings_to_generator(monkeypatch):
    """Pass generation settings to the Gemini generator."""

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
        timeout_seconds=45,
        max_retries=3,
        log_level="INFO",
    )

    generator_mock = Mock(return_value=Mock())

    monkeypatch.setattr("src.api.main.Settings", lambda: settings)
    monkeypatch.setattr("src.api.main.GeminiEmbeddingModel", Mock())
    monkeypatch.setattr("src.api.main.ChromaVectorStore", Mock())
    monkeypatch.setattr("src.api.main.Retriever", Mock())
    monkeypatch.setattr("src.api.main.CrossEncoderReranker", Mock())
    monkeypatch.setattr("src.api.main.RetrievalPipeline", Mock())
    monkeypatch.setattr("src.api.main.GeminiGenerator", generator_mock)
    monkeypatch.setattr("src.api.main.ChatService", Mock())

    with TestClient(app):
        pass

    generator_mock.assert_called_once_with(
        model="test-generation",
        google_api_key="test-key",
        max_output_tokens=100,
        max_context_tokens=200,
        max_input_tokens=300,
        model_context_window_tokens=1000,
        safety_margin_tokens=100,
        timeout_seconds=45,
        max_retries=3,
    )
