from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config.settings import Settings


def test_settings_loads_default_configuration():
    """Load the default application configuration."""
    settings = Settings(_env_file=None, google_api_key="test-key")

    assert settings.google_api_key == "test-key"
    assert settings.embedding_model == "gemini-embedding-001"
    assert settings.generation_model == "gemini-3.8-flash"
    assert settings.reranker_model == "BAAI/bge-reranker-v2-m3"
    assert settings.chroma_persist_directory == (
        Path(__file__).resolve().parents[2] / "data" / "chroma"
    )


def test_settings_rejects_missing_google_api_key(monkeypatch):
    """Require a Google API key."""
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)

def test_settings_rejects_empty_google_api_key():
    """Reject an empty Google API key."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, google_api_key="")


@pytest.mark.parametrize(
    "value",
    [0, -1],
)
def test_settings_rejects_non_positive_token_limits(value):
    """Reject non-positive token budgets."""
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            google_api_key="test-key",
            max_output_tokens=value,
        )


def test_settings_accepts_custom_configuration():
    """Allow application settings to be overridden."""
    settings = Settings(
        _env_file=None,
        google_api_key="test-key",
        generation_model="custom-model",
        max_output_tokens=2048,
    )

    assert settings.generation_model == "custom-model"
    assert settings.max_output_tokens == 2048
    
    
def test_settings_rejects_context_budget_greater_than_input_budget():
    """Reject a context budget larger than the input budget."""

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            google_api_key="test-key",
            max_context_tokens=9000,
            max_input_tokens=8000,
        )


def test_settings_rejects_token_budgets_exceeding_model_window():
    """Reject token budgets that exceed the model context window."""

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            google_api_key="test-key",
            max_input_tokens=8000,
            max_output_tokens=2000,
            safety_margin_tokens=1024,
            model_context_window_tokens=10000,
        )
        

def test_settings_loads_default_timeout_and_retries():
    """Load default generation request settings."""
    settings = Settings(_env_file=None, google_api_key="test-key")

    assert settings.timeout_seconds == 20
    assert settings.max_retries == 2


def test_settings_accepts_custom_timeout_and_retries():
    """Allow custom generation request settings."""
    settings = Settings(
        _env_file=None,
        google_api_key="test-key",
        timeout_seconds=60,
        max_retries=3,
    )

    assert settings.timeout_seconds == 60
    assert settings.max_retries == 3


@pytest.mark.parametrize("value", [0, -1])
def test_settings_rejects_non_positive_timeout(value):
    """Reject non-positive request timeouts."""
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            google_api_key="test-key",
            timeout_seconds=value,
        )


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_settings_rejects_invalid_max_retries(value):
    """Reject invalid retry counts."""
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            google_api_key="test-key",
            max_retries=value,
        )
