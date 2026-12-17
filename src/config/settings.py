from pathlib import Path

from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Manage application configuration and environment variables."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    google_api_key: str = Field(min_length=1)

    embedding_model: str = "gemini-embedding-001"
    generation_model: str = "gemini-3.8-flash"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    chroma_persist_directory: Path = PROJECT_ROOT / "data" / "chroma"
    chroma_collection_name: str = "ml_knowledge_base"

    max_output_tokens: int = Field(default=1024, gt=0)
    max_context_tokens: int = Field(default=4000, gt=0)
    max_input_tokens: int = Field(default=8000, gt=0)
    model_context_window_tokens: int = Field(default=1_048_576, gt=0)
    safety_margin_tokens: int = Field(default=1024, gt=0)
    
    timeout_seconds: float = Field(default=20, gt=0)
    max_retries: int = Field(default=2, ge=1)
    
    log_level: Literal[
    "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
        ] = "INFO"
    
    cors_origins: list[str] = ["http://localhost:5173"]
    
    @model_validator(mode="after")
    def validate_token_budgets(self) -> "Settings":
        """Validate relationships between token budget settings."""

        if self.max_context_tokens > self.max_input_tokens:
            raise ValueError(
                "max_context_tokens cannot exceed max_input_tokens"
            )

        total_tokens = (
            self.max_input_tokens
            + self.max_output_tokens
            + self.safety_margin_tokens
        )

        if total_tokens > self.model_context_window_tokens:
            raise ValueError(
                "Input, output, and safety budgets exceed the model context window"
            )

        return self