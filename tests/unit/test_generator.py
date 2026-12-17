from unittest.mock import Mock

import pytest

from langchain_core.documents import Document
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)

from dataclasses import FrozenInstanceError
from src.generation.dto import GenerationEvidence, GenerationResult

from src.generation.generator import GeminiGenerator

from src.generation.exceptions import GenerationError

from src.generation.schemas import EvidenceItem, StructuredGeneration

@pytest.fixture
def generator():
    """Create a generator with a mocked Gemini model."""

    instance = GeminiGenerator.__new__(GeminiGenerator)
    instance.max_context_tokens = 4000
    instance.max_input_tokens = 8000
    instance.max_output_tokens = 1024
    instance.model_context_window_tokens = 1_048_576
    instance.safety_margin_tokens = 1024
    instance.model = Mock()
    instance.structured_model = instance.model
    instance.model.get_num_tokens_from_messages.return_value = 100
    instance.model.get_num_tokens.return_value = 100
    
    return instance


def test_generator_initializes_model(monkeypatch):
    """Verify Gemini model initialization parameters."""

    mock_model = Mock()
    mock_structured_model = Mock()

    mock_model.with_structured_output.return_value = mock_structured_model

    model_factory = Mock(return_value=mock_model)

    monkeypatch.setattr(
        "src.generation.generator.ChatGoogleGenerativeAI",
        model_factory,
    )

    instance = GeminiGenerator(
        model="test-model",
        max_output_tokens=500,
        timeout_seconds=45,
        max_retries=3,
    )

    mock_model.with_structured_output.assert_called_once_with(
        StructuredGeneration,
        method="json_schema",
    )

    assert instance.structured_model is mock_structured_model
    
    model_factory.assert_called_once_with(
        model="test-model",
        max_output_tokens=500,
        timeout=45,
        max_retries=3,
        thinking_level="low",
    )

    assert instance.model is mock_model

def test_generator_passes_api_key_to_client(monkeypatch):
    """Pass the API key to the Gemini generation client."""

    mock_model = Mock()
    model_factory = Mock(return_value=mock_model)

    monkeypatch.setattr(
        "src.generation.generator.ChatGoogleGenerativeAI",
        model_factory,
    )

    instance = GeminiGenerator(
        model="test-model",
        google_api_key="test-api-key",
        max_output_tokens=500,
    )

    model_factory.assert_called_once_with(
        model="test-model",
        api_key="test-api-key",
        max_output_tokens=500,
        timeout=20,
        max_retries=2,
        thinking_level="low",
    )

    assert instance.model is mock_model


@pytest.mark.parametrize("api_key", ["", "   ", 123])
def test_generator_rejects_invalid_api_key(monkeypatch, api_key):
    """Reject invalid API keys before creating the client."""

    model_factory = Mock()

    monkeypatch.setattr(
        "src.generation.generator.ChatGoogleGenerativeAI",
        model_factory,
    )

    with pytest.raises(ValueError, match="Google API key"):
        GeminiGenerator(google_api_key=api_key)

    model_factory.assert_not_called()

def test_init_rejects_context_budget_exceeding_input_budget():
    """Reject a context budget larger than the total input budget."""

    with pytest.raises(
        ValueError,
        match="max_context_tokens cannot exceed max_input_tokens",
    ):
        GeminiGenerator(
            max_context_tokens=5000,
            max_input_tokens=4000,
        )


def test_format_context_adds_source_information(generator):
    """Verify documents are formatted with source IDs and page numbers."""

    documents = [
        Document(
            page_content="First document content",
            metadata={
                "document_id": "book-1",
                "page": 0,
            },
        ),
        Document(
            page_content="Second document content",
            metadata={
                "document_id": "book-2",
            },
        ),
    ]

    context, context_documents = generator._format_context(documents)

    assert "[Source 1 | book-1, Page 1]" in context
    assert "First document content" in context
    assert "[Source 2 | book-2]" in context
    assert "Second document content" in context
    assert context_documents == documents


def test_generate_passes_messages_to_model(generator):
    """Verify query, context, and chat history reach Gemini."""

    documents = [
        Document(
            page_content="Overfitting occurs when a model memorizes training data.",
            metadata={
                "document_id": "ml-book",
                "page": 10,
            },
        )
    ]

    chat_history = [
        HumanMessage(content="What is overfitting?"),
        AIMessage(content="It happens when a model memorizes training data."),
    ]

    generator.structured_model.invoke.return_value = StructuredGeneration(
        answer="Regularization can help prevent overfitting. [Source 1]",
    )

    result = generator.generate(
        "How can we prevent it?",
        documents,
        chat_history=chat_history,
    )

    messages = generator.structured_model.invoke.call_args.args[0]

    assert len(messages) == 4
    assert isinstance(messages[0], SystemMessage)
    assert messages[1] is chat_history[0]
    assert messages[2] is chat_history[1]
    assert isinstance(messages[3], HumanMessage)

    assert "Overfitting occurs" in messages[3].content
    assert "How can we prevent it?" in messages[3].content

    assert result.answer == (
        "Regularization can help prevent overfitting. [Source 1]"
    )
    assert result.context_documents == documents


@pytest.mark.parametrize("query", ["", "   "])
def test_generate_rejects_empty_query(generator, query):
    """Verify empty queries raise a ValueError."""

    with pytest.raises(ValueError, match="Query cannot be empty"):
        generator.generate(query, [Document(page_content="Some content")])


@pytest.mark.parametrize("query", [None, 123])
def test_generate_rejects_non_string_query(generator, query):
    """Verify non-string queries raise a TypeError."""

    with pytest.raises(TypeError, match="Query must be a string"):
        generator.generate(query, [Document(page_content="Some content")])

def test_generate_returns_fallback_when_no_documents_exist(generator):
    """Verify generation is skipped when no documents are available."""

    result = generator.generate("What is machine learning?", [])

    assert result.answer == (
        "I don't have enough information to answer this question."
    )
    assert result.context_documents == []

    generator.structured_model.invoke.assert_not_called()


@pytest.mark.parametrize(
    "documents",
    [
        [Document(page_content="   ")],
        ["Invalid document"],
    ],
)
def test_generate_rejects_invalid_documents(generator, documents):
    """Verify every retrieved document must contain valid text."""

    with pytest.raises(ValueError, match="valid text"):
        generator.generate("Test query", documents)


@pytest.mark.parametrize("chat_history", ["invalid history", 123])
def test_generate_rejects_non_list_chat_history(generator, chat_history):
    """Verify non-list chat history raises a TypeError."""
    with pytest.raises(TypeError, match="Chat history must be a list"):
        generator.generate("Test query", [Document(page_content="Some content")],
                            chat_history=chat_history)

def test_generate_rejects_invalid_message_type(generator):
    """Verify unsupported message types raise a ValueError."""
    with pytest.raises(ValueError, match="Chat history can only contain"):
        generator.generate(
            "Test query",
            [Document(page_content="Some content")],
            chat_history=[SystemMessage(content="Not allowed")],
        )

def test_generate_accepts_missing_chat_history(generator):
    """Verify generation works without previous conversation messages."""

    generator.structured_model.invoke.return_value = StructuredGeneration(
        answer="Test answer",
    )

    result = generator.generate(
        "Test query",
        [Document(page_content="Some content")],
    )

    messages = generator.structured_model.invoke.call_args.args[0]

    assert len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)
    assert result.answer == "Test answer"


@pytest.mark.parametrize(
    "response",
    [None, {}, "invalid response"],
)
def test_generate_rejects_invalid_structured_response(
    generator,
    response,
):
    """Reject responses that do not match the structured generation schema."""

    generator.structured_model.invoke.return_value = response

    with pytest.raises(
        RuntimeError,
        match="invalid structured response",
    ):
        generator.generate(
            "Test query",
            [Document(page_content="Some content")],
        )  

@pytest.mark.parametrize(
    "documents",
    [None, "invalid", 123, {}],
)
def test_generate_rejects_non_list_documents(generator, documents):
    """Reject documents that are not provided as a list."""

    with pytest.raises(TypeError, match="Documents must be a list"):
        generator.generate("Test query", documents)

    generator.structured_model.invoke.assert_not_called()


def test_generate_includes_chat_history_in_token_budget(generator):
    """Include chat history when checking the input token budget."""

    documents = [
        Document(
            page_content="First document",
            metadata={"document_id": "doc_1"},
        ),
    ]

    chat_history = [
        HumanMessage(content="Previous question"),
        AIMessage(content="Previous answer"),
    ]

    generator.max_input_tokens = 400
    generator._count_message_tokens = Mock(
        side_effect=[500, 300]
    )
    generator.structured_model.invoke.return_value = StructuredGeneration(
        answer="Generated answer",
    )

    result = generator.generate(
        "Current question",
        documents,
        chat_history=chat_history,
    )

    assert result.context_documents == []

    messages = generator.structured_model.invoke.call_args.args[0]

    assert messages[1] is chat_history[0]
    assert messages[2] is chat_history[1]
    assert "First document" not in messages[-1].content

    assert generator._count_message_tokens.call_count == 2


def test_generate_succeeds_without_context_when_prompt_fits(generator):
    """Generate an answer when the prompt fits without retrieved context."""

    documents = [
        Document(
            page_content="First document",
            metadata={"document_id": "doc_1"},
        ),
    ]

    generator.max_input_tokens = 400
    generator._count_message_tokens = Mock(
        side_effect=[500, 300]
    )
    generator.structured_model.invoke.return_value = StructuredGeneration(
        answer="Generated answer",
    )

    result = generator.generate("Test query", documents)

    assert result.answer == "Generated answer"
    assert result.context_documents == []

    messages = generator.structured_model.invoke.call_args.args[0]

    assert "First document" not in messages[-1].content
    assert "<context>" in messages[-1].content

    assert generator._count_message_tokens.call_count == 2
    generator.structured_model.invoke.assert_called_once()
     

def test_format_context_keeps_all_documents_within_budget(generator):
    """Keep all documents when their combined context fits the token budget."""

    documents = [
        Document(
            page_content="First document",
            metadata={"document_id": "book_1", "page": 0},
        ),
        Document(
            page_content="Second document",
            metadata={"document_id": "book_1", "page": 1},
        ),
    ]

    generator._count_tokens = Mock(return_value=100)

    context, context_documents = generator._format_context(documents)

    assert "[Source 1 | book_1, Page 1]" in context
    assert "[Source 2 | book_1, Page 2]" in context
    assert "First document" in context
    assert "Second document" in context
    assert context_documents == documents



def test_format_context_stops_when_token_budget_is_exceeded(generator):
    """Stop adding documents when the next document exceeds the token budget."""

    documents = [
        Document(page_content="First document", metadata={"document_id": "book_1"}),
        Document(page_content="Second document", metadata={"document_id": "book_1"}),
        Document(page_content="Third document", metadata={"document_id": "book_1"}),
    ]

    generator._count_tokens = Mock(side_effect=[500, 300])
    generator.max_context_tokens = 400
    
    context, context_documents = generator._format_context(documents)
    

    assert "First document" in context
    assert "Second document" in context
    assert "Third document" not in context
    assert generator._count_tokens.call_count == 2
    assert context_documents == documents[:2]




def test_format_context_returns_empty_when_no_document_fits_budget(generator):
    """Return empty context when no document fits the token budget."""

    documents = [
        Document(
            page_content="Large document",
            metadata={"document_id": "book_1"},
        ),
    ]

    generator.max_context_tokens = 400
    generator._count_tokens = Mock(return_value=500)

    context, context_documents = generator._format_context(documents)

    assert context == ""
    assert context_documents == []


@pytest.mark.parametrize("messages", ["invalid", None, 123, {}])
def test_count_message_tokens_rejects_non_list(generator, messages):
    """Verify non-list messages raise a TypeError."""
    with pytest.raises(TypeError, match="Messages must be a list"):
        generator._count_message_tokens(messages)

@pytest.mark.parametrize(
    "messages",
    [
        ["Hello"],
        [123],
        [None],
    ],
)
def test_count_message_tokens_rejects_invalid_items(generator, messages):
    """Verify invalid message items raise a TypeError."""
    with pytest.raises(TypeError, match="Every item must be a BaseMessage"):
        generator._count_message_tokens(messages)

def test_count_message_tokens_returns_zero_for_empty_list(generator):
    """Verify empty message lists return zero tokens."""
    assert generator._count_message_tokens([]) == 0
    generator.model.get_num_tokens_from_messages.assert_not_called()
    
def test_count_message_tokens_estimates_locally(generator):
    """Estimate message tokens locally without calling Gemini."""
    messages = [
        SystemMessage(content="x" * 30),
        HumanMessage(content="y" * 9),
    ]

    result = generator._count_message_tokens(messages)

    assert result == (10 + 4) + (3 + 4)
    generator.model.get_num_tokens_from_messages.assert_not_called()
    generator.model.get_num_tokens.assert_not_called()


def test_count_tokens_estimates_locally(generator):
    """Estimate tokens locally (about 3 characters per token)."""

    assert generator._count_tokens("Machine learning") == 6
    assert generator._count_tokens("") == 0
    generator.model.get_num_tokens.assert_not_called()


@pytest.mark.parametrize("text", [None, 123, [], {}])
def test_count_tokens_rejects_non_string(generator, text):
    """Reject non-string input."""

    with pytest.raises(TypeError, match="Text must be a string"):
        generator._count_tokens(text)

    generator.model.get_num_tokens.assert_not_called()


def test_generate_removes_documents_until_prompt_fits(generator):
    """Remove the lowest-priority documents until the prompt fits."""

    documents = [
        Document(
            page_content="First document",
            metadata={"document_id": "doc_1"},
        ),
        Document(
            page_content="Second document",
            metadata={"document_id": "doc_2"},
        ),
        Document(
            page_content="Third document",
            metadata={"document_id": "doc_3"},
        ),
    ]

    generator.max_input_tokens = 400
    generator._count_message_tokens = Mock(
        side_effect=[500, 300]
    )

    generator.structured_model.invoke.return_value = StructuredGeneration(
        answer="Generated answer",
    )
    result = generator.generate("Test query", documents)

    assert result.answer == "Generated answer"
    assert result.context_documents == documents[:2]

    messages = generator.structured_model.invoke.call_args.args[0]
    user_content = messages[-1].content

    assert "First document" in user_content
    assert "Second document" in user_content
    assert "Third document" not in user_content

    assert generator._count_message_tokens.call_count == 2
    
def test_generate_preserves_document_order(generator):
    """Preserve the retrieval ranking order in the final context."""

    documents = [
        Document(
            page_content="First document",
            metadata={"document_id": "doc_1"},
        ),
        Document(
            page_content="Second document",
            metadata={"document_id": "doc_2"},
        ),
    ]

    generator._count_message_tokens = Mock(return_value=100)

    generator.structured_model.invoke.return_value = StructuredGeneration(
        answer="Generated answer",
    )

    generator.generate("Test query", documents)

    messages = generator.structured_model.invoke.call_args.args[0]
    user_content = messages[-1].content

    assert user_content.index("First document") < user_content.index(
        "Second document"
    )
    

def test_generate_raises_when_prompt_cannot_fit(generator):
    """Raise an error when the prompt exceeds the budget without context."""

    documents = [
        Document(
            page_content="First document",
            metadata={"document_id": "doc_1"},
        ),
    ]

    generator.max_input_tokens = 400
    generator._count_message_tokens = Mock(
        side_effect=[500, 500]
    )

    with pytest.raises(
        ValueError,
        match="Prompt exceeds max_input_tokens",
    ):
        generator.generate("Test query", documents)

    assert generator._count_message_tokens.call_count == 2

    second_attempt_messages = (
        generator._count_message_tokens.call_args_list[1].args[0]
    )

    second_attempt_content = second_attempt_messages[-1].content

    assert "<context>" in second_attempt_content
    assert "First document" not in second_attempt_content

    generator.structured_model.invoke.assert_not_called()

    
@pytest.mark.parametrize(
    "parameter",
    [
        "max_output_tokens",
        "max_context_tokens",
        "max_input_tokens",
        "model_context_window_tokens",
        "safety_margin_tokens",
    ],
)
@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
def test_init_rejects_invalid_token_limits(parameter, value):
    """Reject invalid token budget configuration."""

    from unittest.mock import patch

    kwargs = {parameter: value}

    with pytest.raises(ValueError):
        GeminiGenerator(**kwargs)


@pytest.mark.parametrize(
    "timeout",
    [0, -1, -0.5, True, None, "60"],
)
def test_init_rejects_invalid_timeout(timeout):
    """Reject invalid timeout configuration."""

    with pytest.raises(ValueError, match="timeout_seconds"):
        GeminiGenerator(timeout_seconds=timeout)


@pytest.mark.parametrize(
    "retries",
    [0, -1, 1.5, True, None, "3"],
)
def test_init_rejects_invalid_max_retries(retries):
    """Reject invalid retry configuration."""

    with pytest.raises(ValueError, match="max_retries"):
        GeminiGenerator(max_retries=retries)


def test_init_stores_timeout_and_retries(monkeypatch):
    """Store the configured timeout and retry limits."""

    monkeypatch.setattr(
        "src.generation.generator.ChatGoogleGenerativeAI",
        Mock(),
    )

    instance = GeminiGenerator(
        timeout_seconds=45,
        max_retries=3,
    )

    assert instance.timeout_seconds == 45
    assert instance.max_retries == 3


def test_init_uses_default_timeout_and_retries(monkeypatch):
    """Use the default timeout and retry configuration."""

    model_factory = Mock()

    monkeypatch.setattr(
        "src.generation.generator.ChatGoogleGenerativeAI",
        model_factory,
    )

    instance = GeminiGenerator()

    assert instance.timeout_seconds == 20
    assert instance.max_retries == 2

    model_factory.assert_called_once_with(
        model="gemini-3.8-flash",
        max_output_tokens=1024,
        timeout=20,
        max_retries=2,
        thinking_level="low",
    )



def test_generate_drops_citation_to_excluded_source(generator):
    """Reject citations to documents excluded by the context budget."""

    documents = [
        Document(
            page_content="First document",
            metadata={"document_id": "doc_1"},
        ),
        Document(
            page_content="Second document",
            metadata={"document_id": "doc_2"},
        ),
    ]

    generator._count_tokens = Mock(side_effect=[500, 300])
    generator._count_message_tokens = Mock(return_value=100)
    generator.max_context_tokens = 400

    generator.structured_model.invoke.return_value = StructuredGeneration(
        answer="Answer based on [Source 2].",
    )

    result = generator.generate("Test query", documents)

    assert "[Source 2]" not in result.answer

def test_generate_drops_nonexistent_citation(generator):
    """Reject citations that reference nonexistent documents."""

    documents = [
        Document(
            page_content="First document",
            metadata={"document_id": "doc_1"},
        ),
    ]

    generator.structured_model.invoke.return_value = StructuredGeneration(
        answer="Answer based on [Source 2].",
    )

    result = generator.generate("Test query", documents)

    assert "[Source 2]" not in result.answer


def test_init_rejects_budgets_exceeding_model_window():
    """Reject budgets that exceed the model context window."""

    with pytest.raises(ValueError, match="exceed the model context window"):
        GeminiGenerator(
            max_input_tokens=8000,
            max_output_tokens=2000,
            model_context_window_tokens=10000,
            safety_margin_tokens=1000,
        )


def test_init_stores_token_budgets():
    """Store all configured token budgets."""

    from unittest.mock import patch

    with patch(
        "src.generation.generator.ChatGoogleGenerativeAI"
    ):
        instance = GeminiGenerator(
            max_input_tokens=8000,
            max_context_tokens=4000,
            max_output_tokens=1024,
        )

    assert instance.max_input_tokens == 8000
    assert instance.max_context_tokens == 4000
    assert instance.max_output_tokens == 1024
    assert instance.model_context_window_tokens == 1_048_576
    assert instance.safety_margin_tokens == 1024

@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Based on [Source 1] and [Source 2].", "Based on [Source 1] and [Source 2]."),
        ("Based on [Source 1, 2].", "Based on [Source 1][Source 2]."),
        ("Based on [Source 1, Source 2].", "Based on [Source 1][Source 2]."),
        ("Based on [Source 1 | homl-2nd-edition, Page 5].", "Based on [Source 1]."),
        ("Based on [Source 3].", "Based on ."),
        ("Based on [Source 0].", "Based on ."),
        ("Based on [Source abc].", "Based on ."),
        ("Based on [Source 1, 3].", "Based on [Source 1]."),
        ("No citations here.", "No citations here."),
    ],
)
def test_clean_citations(generator, answer, expected):
    """Normalize valid citations and drop invalid ones without failing."""

    assert generator._clean_citations(answer, source_count=2) == expected


def test_generation_result_is_immutable():
    """Prevent modifying a generation result after creation."""

    result = GenerationResult(
        answer="Test answer",
        context_documents=[],
    )

    with pytest.raises(FrozenInstanceError):
        result.answer = "Modified answer"


def test_generate_wraps_model_invocation_errors(generator):
    """Wrap Gemini invocation failures and preserve the original error."""

    original_error = RuntimeError("Gemini service unavailable")
    generator.structured_model.invoke.side_effect = original_error

    with pytest.raises(GenerationError) as exc_info:
        generator.generate(
            "Test query",
            [Document(page_content="Some content")],
        )

    assert exc_info.value.__cause__ is original_error
    generator.structured_model.invoke.assert_called_once()
    
    
def test_validate_evidence_accepts_exact_quote(generator):
    """Accept an exact quotation from its referenced document."""

    document = Document(
        page_content="Overfitting occurs when a model memorizes training data.",
    )

    evidence = [
        EvidenceItem(
            source_index=1,
            quote="memorizes training data",
        )
    ]

    result = generator._validate_evidence(
        evidence,
        [document],
    )

    assert result == [
        GenerationEvidence(
            source_index=1,
            quote="memorizes training data",
        )
    ]


def test_validate_evidence_rejects_quote_not_found_in_document(generator):
    """Discard quotations that do not exist in the referenced document."""

    document = Document(
        page_content="Overfitting occurs when a model memorizes training data.",
    )

    evidence = [
        EvidenceItem(
            source_index=1,
            quote="The model improves its performance.",
        )
    ]

    result = generator._validate_evidence(evidence, [document])

    assert result == []


def test_validate_evidence_rejects_invalid_source_index(generator):
    """Discard evidence referencing a nonexistent document."""

    document = Document(page_content="Some source content.")

    evidence = [
        EvidenceItem(
            source_index=2,
            quote="Some source content.",
        )
    ]

    result = generator._validate_evidence(evidence, [document])

    assert result == []


def test_validate_evidence_preserves_valid_items_and_order(generator):
    """Preserve valid evidence in the order returned by Gemini."""

    documents = [
        Document(page_content="First source contains useful information."),
        Document(page_content="Second source contains additional information."),
    ]

    evidence = [
        EvidenceItem(
            source_index=2,
            quote="additional information",
        ),
        EvidenceItem(
            source_index=1,
            quote="useful information",
        ),
    ]

    result = generator._validate_evidence(evidence, documents)

    assert result == [
        GenerationEvidence(
            source_index=2,
            quote="additional information",
        ),
        GenerationEvidence(
            source_index=1,
            quote="useful information",
        ),
    ]


def test_generate_returns_validated_evidence(generator):
    """Include validated evidence in the generation result."""

    document = Document(
        page_content="Overfitting occurs when a model memorizes training data.",
        metadata={"document_id": "book-1"},
    )

    generator.structured_model.invoke.return_value = StructuredGeneration(
        answer="Overfitting involves memorizing training data. [Source 1]",
        evidence=[
            EvidenceItem(
                source_index=1,
                quote="memorizes training data",
            )
        ],
    )

    result = generator.generate("What is overfitting?", [document])

    assert result.answer == (
        "Overfitting involves memorizing training data. [Source 1]"
    )
    assert result.context_documents == [document]
    assert result.evidence == [
        GenerationEvidence(
            source_index=1,
            quote="memorizes training data",
        )
    ]


def test_generate_discards_invalid_evidence_without_rejecting_answer(generator):
    """Keep the generated answer when its quotation cannot be verified."""

    document = Document(
        page_content="Overfitting occurs when a model memorizes training data.",
    )

    generator.structured_model.invoke.return_value = StructuredGeneration(
        answer="Overfitting involves memorizing training data. [Source 1]",
        evidence=[
            EvidenceItem(
                source_index=1,
                quote="This quotation does not exist.",
            )
        ],
    )

    result = generator.generate("What is overfitting?", [document])

    assert result.answer.startswith("Overfitting")
    assert result.evidence == []