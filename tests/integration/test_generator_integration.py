import os

import pytest
from langchain_core.documents import Document

from src.generation.generator import GeminiGenerator

from src.config.settings import Settings


def create_generator():
    """Create a generator using application settings."""
    settings = Settings()

    return GeminiGenerator(
        model=settings.generation_model,
        google_api_key=settings.google_api_key,
        max_output_tokens=settings.max_output_tokens,
        max_context_tokens=settings.max_context_tokens,
        max_input_tokens=settings.max_input_tokens,
        model_context_window_tokens=settings.model_context_window_tokens,
        safety_margin_tokens=settings.safety_margin_tokens,
        timeout_seconds=settings.timeout_seconds,
        max_retries=settings.max_retries,
    )

@pytest.mark.integration
@pytest.mark.api
@pytest.mark.skipif(
    not os.getenv("GOOGLE_API_KEY"),
    reason="GOOGLE_API_KEY is not configured",
)
def test_generator_returns_grounded_answer():
    """Verify Gemini generates an answer using the provided context."""
    generator = create_generator()
    
    documents = [
        Document(
            page_content="The internal project codename is ORBIT-42.",
            metadata={
                "document_id": "integration-test",
                "page": 0,
            },
        )
    ]

    result = generator.generate(
        query="What is the internal project codename?",
        documents=documents,
    )

    assert isinstance(result.answer, str)
    assert result.answer.strip()
    assert "ORBIT-42" in result.answer
    assert result.context_documents == documents
    
@pytest.mark.integration
@pytest.mark.api
@pytest.mark.skipif(
    not os.getenv("GOOGLE_API_KEY"),
    reason="GOOGLE_API_KEY is not configured",
)
def test_generator_uses_multiple_sources():
    """Verify Gemini retrieves facts from multiple provided sources."""
    generator = create_generator()
    
    documents = [
        Document(
            page_content="The project codename is ORBIT-42.",
            metadata={"document_id": "project-doc", "page": 0},
        ),
        Document(
            page_content="The project is scheduled to launch in March 2027.",
            metadata={"document_id": "schedule-doc", "page": 0},
        ),
    ]

    result = generator.generate(
        query="What is the project codename and launch date?",
        documents=documents,
    )

    assert "ORBIT-42" in result.answer
    assert "March 2027" in result.answer
    assert "[Source 1]" in result.answer
    assert "[Source 2]" in result.answer
    assert result.context_documents == documents
    
@pytest.mark.integration
@pytest.mark.api
@pytest.mark.skipif(
    not os.getenv("GOOGLE_API_KEY"),
    reason="GOOGLE_API_KEY is not configured",
)
def test_generator_uses_chat_history():
    """Verify Gemini understands follow-up questions using chat history."""
    from langchain_core.messages import AIMessage, HumanMessage

    generator = create_generator()
    
    documents = [
        Document(
            page_content="The project codename is ORBIT-42.",
            metadata={"document_id": "project-doc", "page": 0},
        )
    ]

    chat_history = [
        HumanMessage(content="Tell me about the project."),
        AIMessage(content="The project codename is ORBIT-42."),
    ]

    result = generator.generate(
        query="What was its codename?",
        documents=documents,
        chat_history=chat_history,
    )

    assert "ORBIT-42" in result.answer
    assert result.context_documents == documents