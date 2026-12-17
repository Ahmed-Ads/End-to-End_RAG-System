
import math

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings


class GeminiEmbeddingModel(Embeddings):
    """Generate document and query embeddings using Gemini."""

    def __init__(
        self,
        model: str = "gemini-embedding-001",
        *,
        google_api_key: str | None = None
    ) -> None:
        """Initialize the Gemini embedding model."""

        
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Model must be a non-empty string")
        
        if google_api_key is not None and (
            not isinstance(google_api_key, str) or not google_api_key.strip()
        ):
            raise ValueError("Google API key must be a non-empty string")
        
        client_kwargs = {"model": model.strip()}

        if google_api_key is not None:
            client_kwargs["google_api_key"] = google_api_key

        self.client = GoogleGenerativeAIEmbeddings(**client_kwargs)

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Convert documents into embedding vectors."""

        if not texts:
            return []

        return self.client.embed_documents(
            texts,
            task_type="RETRIEVAL_DOCUMENT",
            batch_size=100,
        )

    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        """Convert a search query into an embedding vector."""

        if not text or not text.strip():
            raise ValueError("Query cannot be empty")

        return self.client.embed_query(
            text,
            task_type="RETRIEVAL_QUERY",
        )


def embed_chunks(
    chunks: list[Document],
    embedding_model: Embeddings,
    *,
    batch_size: int = 100,
) -> list[list[float]]:
    """Generate embeddings for chunks in batches."""

    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or not 1 <= batch_size <= 100
    ):
        raise ValueError("batch_size must be an integer between 1 and 100")

    if not chunks:
        return []

    for chunk in chunks:
        if not chunk.page_content or not chunk.page_content.strip():
            raise ValueError("Chunks cannot contain empty text")

    embeddings = []
    expected_dimensions = None

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]

        texts = [
            chunk.page_content
            for chunk in batch
        ]

        batch_embeddings = embedding_model.embed_documents(texts)

        if len(batch_embeddings) != len(batch):
            raise RuntimeError(
                "Number of embeddings does not match number of chunks"
            )

        for vector in batch_embeddings:

            if not isinstance(vector, (list, tuple)) or not vector:
                raise RuntimeError("Received an invalid or empty embedding vector")

            if not all(
                isinstance(value, (int, float)) and not isinstance(value, bool)
                for value in vector
            ):
                raise RuntimeError("Embedding contains non-numeric values")

            if not all(math.isfinite(value) for value in vector):
                raise RuntimeError("Embedding contains non-finite values")

            if expected_dimensions is None:
                expected_dimensions = len(vector)

            elif len(vector) != expected_dimensions:
                raise RuntimeError(
                    "Inconsistent embedding dimensions"
                )

        embeddings.extend(batch_embeddings)

    return embeddings
