
from pathlib import Path
import math

import chromadb
from langchain_core.documents import Document


class ChromaVectorStore:
    """Manage persistent vector storage using Chroma."""

    def __init__(
        self,
        persist_directory: str | Path,
        collection_name: str = "ml_knowledge_base",
    ) -> None:
        """Initialize a persistent Chroma collection."""

        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    def add_embeddings(
        self,
        chunks: list[Document],
        embeddings: list[list[float]],
        *,
        batch_size: int = 100,
    ) -> int:
        """Store document chunks and their precomputed embeddings."""

        if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or not 1 <= batch_size <= 100
        ):
            raise ValueError("batch_size must be an integer between 1 and 100")
        
        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks must match number of embeddings"
            )

        if not chunks:
            return 0

        chunk_ids = []

        for chunk in chunks:
            metadata = chunk.metadata

            if not isinstance(metadata, dict):
                raise ValueError("Chunk metadata must be a dictionary")

            chunk_id = metadata.get("chunk_id")

            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError("Every chunk must have a valid chunk_id")

            chunk_ids.append(chunk_id)

            for key, value in metadata.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError("Metadata keys must be non-empty strings")

                if value is None:
                    continue

                if not isinstance(value, (str, int, float, bool)):
                    raise ValueError(f"Unsupported metadata value type for key: {key}")

                if isinstance(value, float) and not math.isfinite(value):
                    raise ValueError(f"Metadata value must be finite for key: {key}")

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Chunk IDs must be unique")
        
        
        for vector in embeddings:
            if not isinstance(vector, (list, tuple)) or not vector:
                raise ValueError("Embeddings must contain non-empty vectors")

        expected_dimensions = len(embeddings[0])

        if expected_dimensions == 0:
            raise ValueError("Embeddings cannot be empty")

        for vector in embeddings:
            if len(vector) != expected_dimensions:
                raise ValueError("Inconsistent embedding dimensions")

            if not all(
                isinstance(value, (int, float)) and not isinstance(value, bool)
                for value in vector
            ):
                raise ValueError("Embeddings contain non-numeric values")
            
            if not all(math.isfinite(value) for value in vector):
                raise ValueError("Embeddings contain non-finite values")

        for start in range(0, len(chunks), batch_size):
            end = start + batch_size

            batch_chunks = chunks[start:end]
            batch_embeddings = embeddings[start:end]

            self.collection.upsert(
                ids=chunk_ids[start:end],
                documents=[
                    chunk.page_content
                    for chunk in batch_chunks
                ],
                metadatas=[
                    {
                        key: value
                        for key, value in chunk.metadata.items()
                        if value is not None
                    }
                    for chunk in batch_chunks
                ],
                embeddings=batch_embeddings,
            )

        return len(chunks)

    def count(self) -> int:
        """Return the number of stored chunks."""

        return self.collection.count()
    
    
    def search_by_embedding(
    self,
    query_embedding: list[float],
    *,
    k: int = 5,
    where: dict | None = None,
    ) -> list[tuple[Document, float]]:
        """Retrieve the closest chunks using cosine distance."""
        
        if not isinstance(query_embedding, (list, tuple)) or not query_embedding:
            raise ValueError("Query embedding must be a non-empty vector")

        if not all(
                isinstance(value, (int, float)) and not isinstance(value, bool)
                for value in query_embedding
            ):
                raise ValueError("Query embedding contains non-numeric values")

        if not all(math.isfinite(value) for value in query_embedding):
            raise ValueError("Query embedding contains non-finite values")

        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer")

        collection_count = self.count()

        if collection_count == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, collection_count),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        documents = results["documents"]
        metadatas = results["metadatas"]
        distances = results["distances"]

        if not all(
            isinstance(values, list) and len(values) == 1
            and isinstance(values[0], list)
            for values in (documents, metadatas, distances)
        ):
            raise RuntimeError("Invalid structure in Chroma query results")

        documents = documents[0]
        metadatas = metadatas[0]
        distances = distances[0]

        if not (
            len(documents) == len(metadatas) == len(distances)
        ):
            raise RuntimeError("Inconsistent Chroma query result lengths")

        retrieved_chunks = []

        for document_text, metadata, distance in zip(
            documents, metadatas, distances
        ):
            if not isinstance(document_text, str):
                raise RuntimeError("Invalid document text in query results")

            if not isinstance(metadata, dict):
                raise RuntimeError("Invalid metadata in query results")

            if (
                not isinstance(distance, (int, float))
                or isinstance(distance, bool)
                or not math.isfinite(distance)
            ):
                raise RuntimeError("Invalid distance in query results")

            document = Document(
                page_content=document_text,
                metadata=metadata,
            )

            retrieved_chunks.append((document, distance))

        return retrieved_chunks
    
